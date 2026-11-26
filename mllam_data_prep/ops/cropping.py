from typing import Optional, Tuple, Union

import numpy as np
import shapely
import spherical_geometry as sg
import xarray as xr
from spherical_geometry.polygon import SphericalPolygon

# Maximum number of (point, arc) pairs evaluated at once when computing the
# distance to the convex hull boundary. Each intermediate array of this size
# takes 8 bytes per element, so this keeps the peak memory use to a few
# hundred MB, independent of the number of grid points.
MAX_POINT_ARC_PAIRS_PER_CHUNK = 2**22

# Cross products with a norm below this are treated as zero, i.e. the two arc
# endpoints are considered identical
_DEGENERATE_ARC_TOLERANCE = 1.0e-12


def _get_latlon_coords(da: xr.DataArray) -> tuple:
    """
    Get the latlon coordinates of a DataArray.

    Parameters
    ----------
    da : xarray.DataArray
        The data.

    Returns
    -------
    tuple (xarray.DataArray, xarray.DataArray)
        The latitude and longitude coordinates.
    """
    if "latitude" in da.coords and "longitude" in da.coords:
        return (da.longitude, da.latitude)
    elif "lat" in da.coords and "lon" in da.coords:
        return (da.lon, da.lat)
    else:
        raise Exception("Could not find lat/lon coordinates in DataArray.")


def _lonlat_to_xyz(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """
    Convert lon/lat (in degrees) to (x, y, z) on the unit sphere.

    Parameters
    ----------
    lon : np.ndarray
        Longitudes in degrees.
    lat : np.ndarray
        Latitudes in degrees.

    Returns
    -------
    np.ndarray, shape (*lon.shape, 3)
        The (x, y, z) coordinates on the unit sphere.
    """
    return np.stack(sg.vector.lonlat_to_vector(lon, lat), axis=-1)


def _convex_hull_vertices(hull: SphericalPolygon) -> np.ndarray:
    """
    Get the vertices of a convex hull as (x, y, z) unit vectors, without the
    closing point (spherical_geometry returns the boundary as a closed ring,
    i.e. with the first point repeated as the last).

    Parameters
    ----------
    hull : SphericalPolygon
        The convex hull.

    Returns
    -------
    np.ndarray, shape (n_vertices, 3)
        The vertices of the convex hull.
    """
    hull_lon, hull_lat = next(hull.to_lonlat())
    vertices = _lonlat_to_xyz(np.asarray(hull_lon), np.asarray(hull_lat))
    if len(vertices) > 1 and np.allclose(vertices[0], vertices[-1]):
        vertices = vertices[:-1]
    return vertices


def _hull_centre_and_radius(vertices: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Compute a centre direction for the convex hull and the angular radius of a
    spherical cap around this centre that contains the hull.

    The centre is the normalised mean of the hull vertices. The hull must fit
    within the open hemisphere around this centre, which is required for the
    convex hull to be well-defined and for the gnomonic projection used in
    `create_convex_hull_mask`.

    Parameters
    ----------
    vertices : np.ndarray, shape (n_vertices, 3)
        The vertices of the convex hull.

    Returns
    -------
    centre : np.ndarray, shape (3,)
        The centre direction (unit vector).
    radius : float
        The angular radius (in radians) of the spherical cap around `centre`
        that contains all the vertices (and therefore the whole hull).
    """
    centre = vertices.mean(axis=0)
    norm = np.linalg.norm(centre)
    if norm < _DEGENERATE_ARC_TOLERANCE:
        raise ValueError(
            "Could not determine a centre for the convex hull of the reference "
            "domain. The reference domain must fit within a hemisphere."
        )
    centre = centre / norm

    cos_vertex_to_centre = vertices @ centre
    if np.any(cos_vertex_to_centre <= _DEGENERATE_ARC_TOLERANCE):
        raise ValueError(
            "The convex hull of the reference domain does not fit within a "
            "hemisphere. Cropping with a convex hull requires the reference "
            "(interior) domain to fit within a hemisphere."
        )
    radius = float(np.arccos(np.clip(cos_vertex_to_centre.min(), -1.0, 1.0)))
    return centre, radius


def _gnomonic_projection(
    xyz: np.ndarray, centre: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Project points on the unit sphere onto the plane tangent to the sphere at
    `centre` (gnomonic projection). Great circles map to straight lines in this
    projection, so a spherical polygon that lies within the hemisphere around
    `centre` maps exactly to a planar polygon.

    Only points with `xyz @ centre > 0` have a meaningful projection; the
    projected coordinates of other points should be ignored.

    Parameters
    ----------
    xyz : np.ndarray, shape (n_points, 3)
        Points on the unit sphere.
    centre : np.ndarray, shape (3,)
        Unit vector defining the projection centre.

    Returns
    -------
    np.ndarray, shape (n_points, 2)
        The projected coordinates.
    np.ndarray, shape (n_points,)
        The cosine of the angle between each point and `centre`.
    """
    # build an orthonormal basis (e1, e2) for the tangent plane at `centre`,
    # starting from the axis least aligned with `centre`
    axis = np.zeros(3)
    axis[np.argmin(np.abs(centre))] = 1.0
    e1 = np.cross(centre, axis)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(centre, e1)

    cos_to_centre = xyz @ centre
    with np.errstate(divide="ignore", invalid="ignore"):
        projected = (xyz @ np.stack([e1, e2], axis=1)) / cos_to_centre[:, None]
    return projected, cos_to_centre


def create_convex_hull_mask(ds: xr.Dataset, ds_reference: xr.Dataset) -> xr.DataArray:
    """
    Create a grid-point mask for lat/lon coordinates in `da` indicating which
    points are interior to the convex hull of the lat/lon coordinates of
    `da_ref`.

    The containment test is done by projecting both the hull vertices and the
    grid points with a gnomonic projection centred on the hull. Since great
    circles map to straight lines in this projection, the spherical convex
    hull maps exactly to a planar polygon, and the containment test can be
    done for all points at once with `shapely.contains_xy`. Points on the far
    side of the projection centre are always outside the hull. This requires
    the reference domain to fit within a hemisphere.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset for which to create the mask.
    ds_reference : xarray.Dataset
        The reference dataset from which to create the convex hull of the coordinates.

    Returns
    -------
    xarray.DataArray
        A boolean mask indicating which points in `ds_reference` are interior
        to the convex hull.
    xarray.Dataset
        A dataset containing lat lon coordinates for points in `ds` making up
        the convex hull.
    """
    da_lon, da_lat = _get_latlon_coords(ds)
    da_lon_ref, da_lat_ref = _get_latlon_coords(ds_reference)

    assert da_lat.dims == da_lon.dims
    assert da_lat_ref.dims == da_lon_ref.dims

    # latlon to (x, y, z) on unit sphere
    da_ref_xyz = _latlon_to_unit_sphere_xyz(da_lat=da_lat_ref, da_lon=da_lon_ref)

    chull_lam = SphericalPolygon.convex_hull(da_ref_xyz.values)

    vertices = _convex_hull_vertices(chull_lam)
    centre, radius = _hull_centre_and_radius(vertices)

    hull_xy, _ = _gnomonic_projection(vertices, centre)
    hull_polygon = shapely.Polygon(hull_xy)
    shapely.prepare(hull_polygon)

    # only points within the spherical cap around the hull centre can be
    # inside the hull, so only those need the containment test
    xyz = _lonlat_to_xyz(da_lon.values.ravel(), da_lat.values.ravel())
    pts_xy, cos_to_centre = _gnomonic_projection(xyz, centre)
    in_cap = cos_to_centre >= np.cos(radius) - _DEGENERATE_ARC_TOLERANCE
    interior_mask = np.zeros(xyz.shape[0], dtype=bool)
    interior_mask[in_cap] = shapely.contains_xy(
        hull_polygon, pts_xy[in_cap, 0], pts_xy[in_cap, 1]
    )

    da_interior_mask = xr.DataArray(
        interior_mask.reshape(da_lon.shape), coords=da_lon.coords, dims=da_lon.dims
    )
    da_interior_mask.attrs[
        "long_name"
    ] = "contained in convex hull of source dataset (da_ref)"

    # Get points at edge of convex hull
    chull_lam_lon, chull_lam_lat = list(chull_lam.to_lonlat())[0]
    chull_lat_lons = xr.Dataset(
        coords={
            "lon": (["grid_index_ref"], chull_lam_lon),
            "lat": (["grid_index_ref"], chull_lam_lat),
        }
    )

    return da_interior_mask, chull_lat_lons


def _latlon_to_unit_sphere_xyz(
    da_lat: xr.DataArray, da_lon: xr.DataArray
) -> xr.DataArray:
    """
    Convert lat/lon coordinates to (x, y, z) on the unit sphere.

    Parameters
    ----------
    da_lat : xarray.DataArray
        Latitude coordinates.
    da_lon : xarray.DataArray
        Longitude coordinates.

    Returns
    -------
    xr.DataArray
        The (x, y, z) coordinates on the unit sphere as an xarray.DataArray
        with dimensions (grid_index, component).
    """
    pts_xyz = np.array(sg.vector.lonlat_to_vector(da_lon, da_lat)).T
    da_xyz = xr.DataArray(
        pts_xyz, coords=da_lat.coords, dims=list(da_lat.dims) + ["xyz"]
    )
    return da_xyz


def _cos_distance_to_arcs(
    point_cartesian: np.ndarray,
    arc_start_cartesian: np.ndarray,
    arc_end_cartesian: np.ndarray,
) -> np.ndarray:
    """
    Compute the cosine of the shortest angular distance from each point to
    each arc. See `shortest_distance_to_arc` for details.

    Parameters
    ----------
    point_cartesian : np.ndarray, shape (num_points, 3)
        Points to measure distance from
    arc_start_cartesian : np.ndarray, shape (num_arcs, 3)
        Start points of the arcs
    arc_end_cartesian : np.ndarray, shape (num_arcs, 3)
        End points of the arcs

    Returns
    -------
    np.ndarray, shape (num_points, num_arcs)
        The cosine of the distances
    """
    # normal vector to the plane of the great circle through each arc
    normal_vector = np.cross(arc_start_cartesian, arc_end_cartesian)
    normal_norm = np.linalg.norm(normal_vector, axis=-1)
    is_degenerate = normal_norm <= _DEGENERATE_ARC_TOLERANCE
    normal_vector = normal_vector / np.where(is_degenerate, 1.0, normal_norm)[:, None]

    # The projection q of a point p onto the great circle is between the arc
    # endpoints a and b if (a x q) . n >= 0 and (q x b) . n >= 0. Since q is a
    # positive multiple of p - (p . n) n, this is the same as
    # p . (n x a) >= 0 and p . (b x n) >= 0
    is_between_arc = (
        (point_cartesian @ np.cross(normal_vector, arc_start_cartesian).T >= 0)
        & (point_cartesian @ np.cross(arc_end_cartesian, normal_vector).T >= 0)
        & ~is_degenerate
    )

    # cosine of the angle between each point and its projection onto the great
    # circle: cos(asin(|p . n|)) = sqrt(1 - (p . n)^2)
    sin_to_great_circle = point_cartesian @ normal_vector.T
    cos_to_great_circle = np.sqrt(np.clip(1.0 - sin_to_great_circle**2, 0.0, 1.0))

    # cosine of the distance to the nearest endpoint (the largest cosine is the
    # shortest distance)
    cos_to_endpoint = np.maximum(
        point_cartesian @ arc_start_cartesian.T, point_cartesian @ arc_end_cartesian.T
    )

    return np.clip(
        np.where(is_between_arc, cos_to_great_circle, cos_to_endpoint), -1.0, 1.0
    )


def shortest_distance_to_arc(
    point_cartesian: np.ndarray,
    arc_start_cartesian: np.ndarray,
    arc_end_cartesian: np.ndarray,
) -> np.ndarray:
    """
    Compute shortest haversine distance from a set of points to one or more
    arcs on the surface of the sphere. All points are assumed to be on the
    surface of a sphere of the same radius (e.g. the unit sphere) given in
    Cartesian (x, y, z) coordinates.

    Arcs with identical endpoints are treated as a single point, i.e. the
    distance to the endpoint is returned. Arcs with antipodal endpoints don't
    define a unique great circle and are not supported (the convex hull of a
    domain that fits within a hemisphere never has such arcs).

    Parameters
    ----------
    point_cartesian : np.ndarray, shape (num_points, 3)
        Points to measure distance from
    arc_start_cartesian : np.ndarray, shape (3,) or (num_arcs, 3)
        Start point(s) of the arc(s)
    arc_end_cartesian : np.ndarray, shape (3,) or (num_arcs, 3)
        End point(s) of the arc(s)

    Returns
    -------
    np.ndarray, shape (num_points,) for a single arc, or (num_points, num_arcs)
        The distances in radians
    """
    point_cartesian = np.asarray(point_cartesian)
    arc_start_cartesian = np.asarray(arc_start_cartesian)
    arc_end_cartesian = np.asarray(arc_end_cartesian)

    single_arc = arc_start_cartesian.ndim == 1
    cos_distances = _cos_distance_to_arcs(
        point_cartesian,
        np.atleast_2d(arc_start_cartesian),
        np.atleast_2d(arc_end_cartesian),
    )
    distances = np.arccos(cos_distances)

    if single_arc:
        return distances[:, 0]
    return distances


def _min_distance_to_arcs(
    point_cartesian: np.ndarray,
    arc_start_cartesian: np.ndarray,
    arc_end_cartesian: np.ndarray,
) -> np.ndarray:
    """
    Compute the minimum distance (in radians) from each point to any of the
    arcs, in chunks over the points so that the memory use is bounded by
    `MAX_POINT_ARC_PAIRS_PER_CHUNK`.

    Parameters
    ----------
    point_cartesian : np.ndarray, shape (num_points, 3)
        Points to measure distance from
    arc_start_cartesian : np.ndarray, shape (num_arcs, 3)
        Start points of the arcs
    arc_end_cartesian : np.ndarray, shape (num_arcs, 3)
        End points of the arcs

    Returns
    -------
    np.ndarray, shape (num_points,)
        The minimum distances in radians
    """
    n_points = point_cartesian.shape[0]
    n_arcs = arc_start_cartesian.shape[0]
    chunk_size = max(1, MAX_POINT_ARC_PAIRS_PER_CHUNK // max(n_arcs, 1))

    max_cos_distance = np.empty(n_points)
    for i in range(0, n_points, chunk_size):
        chunk = slice(i, i + chunk_size)
        max_cos_distance[chunk] = _cos_distance_to_arcs(
            point_cartesian[chunk], arc_start_cartesian, arc_end_cartesian
        ).max(axis=1)

    # the largest cosine corresponds to the smallest distance
    return np.arccos(max_cos_distance)


def distance_to_convex_hull_boundary(
    ds: xr.Dataset,
    ds_reference: xr.Dataset,
    grid_index_dim: str = "grid_index",
    include_convex_hull_mask: bool = False,
    max_distance: Optional[float] = None,
) -> Union[xr.DataArray, Tuple[xr.DataArray, xr.DataArray]]:
    """
    For all points in `ds` that are external to the convex hull of the points in
    `ds_reference`, calculate the minimum distance to the convex hull boundary.

    The method goes through the following steps:
    1. Create a mask for the points in `ds` from the convex hull of the points
       in `ds_reference`.
    2. Find the points in `ds` that are external to the convex hull.
    3. If `max_distance` is given, skip points that are certainly further
       than `max_distance` from the convex hull. The hull lies within a
       spherical cap with centre `c` and radius `R`, so
       `dist(p, hull) >= dist(p, c) - R`.
    4. For each remaining point in `ds` external to the convex hull,
       calculate the minimum distance to the convex hull boundary. The
       distance is calculated as the shortest distance to any of the arcs
       making up the convex hull boundary.


    Parameters
    ----------
    ds : xarray.Dataset
        The dataset for which to calculate the distance.
    ds_reference : xarray.Dataset
        The reference dataset from which to calculate the convex hull boundary.
    grid_index_dim : str, optional
        The name of the grid index dimension in `ds` and `ds_reference`.
    include_convex_hull_mask : bool, optional
        Whether to include the convex hull mask in the output.
    max_distance : float, optional
        If given, the distance (in radians) beyond which the exact distance is
        not needed. Points that are certainly further away than this from the
        convex hull boundary are assigned a distance of `np.inf`. All points
        closer than `max_distance` get their exact distance.

    Returns
    -------
    da_mindist_to_ref : xarray.DataArray
        The minimum distance to the convex hull boundary.
    da_ch_mask : xarray.DataArray
        The convex hull mask (only if `include_convex_hull_mask` is True).

    """
    # rename the grid index dimension in ds_reference to avoid conflicts (since
    # the grid index dimension otherwise has the same name in both datasets,
    # and later we will want to find the minimum distance for each point in ds
    # to all points in ds_reference)
    ds_reference_separate_gridindex = ds_reference.rename(
        {grid_index_dim: "grid_index_ref"}
    )

    # create a mask from the convex hull of ds_reference for the grid points in ds
    da_ch_mask, ds_chull_lat_lons = create_convex_hull_mask(
        ds=ds, ds_reference=ds_reference_separate_gridindex
    )

    # only consider points that are external to the convex hull
    ds_exterior = ds.where(~da_ch_mask, drop=True)
    ds_exterior_lon, ds_exterior_lat = _get_latlon_coords(ds_exterior)

    xyz = _lonlat_to_xyz(ds_exterior_lon.values, ds_exterior_lat.values)

    chull_lon, chull_lat = _get_latlon_coords(ds_chull_lat_lons)
    vertices = _lonlat_to_xyz(chull_lon.values, chull_lat.values)
    if len(vertices) > 1 and np.allclose(vertices[0], vertices[-1]):
        vertices = vertices[:-1]

    # arcs making up the convex hull boundary, including the arc from the last
    # to the first vertex
    arc_starts = vertices
    arc_ends = np.roll(vertices, -1, axis=0)

    mindist_to_ref = np.full(xyz.shape[0], np.inf)
    if max_distance is None:
        needs_distance = np.ones(xyz.shape[0], dtype=bool)
    else:
        centre, radius = _hull_centre_and_radius(vertices)
        dist_to_centre = np.arccos(np.clip(xyz @ centre, -1.0, 1.0))
        needs_distance = dist_to_centre - radius <= max_distance

    mindist_to_ref[needs_distance] = _min_distance_to_arcs(
        xyz[needs_distance], arc_starts, arc_ends
    )

    da_mindist_to_ref = xr.DataArray(
        mindist_to_ref, coords=ds_exterior_lat.coords, dims=ds_exterior_lat.dims
    )
    da_mindist_to_ref.attrs[
        "long_name"
    ] = "minimum distance to convex hull boundary of reference dataset"
    da_mindist_to_ref.attrs["units"] = "radians"

    if include_convex_hull_mask:
        return da_mindist_to_ref, da_ch_mask

    return da_mindist_to_ref


def _mask_with_common_dim(da_mask, ds):
    """
    Apply mask to all variables in `ds` that share dimension(s) with `da_mask`.

    Parameters
    ----------
    da_mask : xarray.DataArray
        The mask.
    ds : xarray.Dataset
        The dataset to mask.

    Returns
    -------
    xarray.Dataset
        The masked dataset including the variables that don't share
        dimension(s) with the mask (these are simply copied over).
    """
    mask_dims = da_mask.dims
    vars_with_dims = [
        v for v in ds.data_vars if all(d in ds[v].dims for d in mask_dims)
    ]
    vars_without_dims = [v for v in ds.data_vars if v not in vars_with_dims]

    ds_masked = ds.drop_vars(vars_without_dims).where(da_mask, drop=True)
    ds_masked = xr.merge([ds_masked, ds[vars_without_dims]])
    return ds_masked


def crop_with_convex_hull(
    ds: xr.Dataset,
    ds_reference: xr.Dataset,
    grid_index_dim: str = "grid_index",
    margin_thickness: float = 2.0,
    include_interior_points: bool = True,
    return_mask=False,
) -> xr.Dataset:
    """
    Crop grid points (with coordinates given in lat/lon) in `ds` that are
    within a certain distance (within the margin of a given width) of the
    convex hull boundary of the points in `ds_reference`. The margin is
    measured in degrees.

    ┌──────────────────────────────────────┐
    │ Margin                               │
    │     ┌────── Convex hull ───────┐     │
    │     │                          │     │
    │     │ included if              │     │
    │     │ include_interior == True │     │
    │     │                          │     │
    │<--->│                          │     │
    │  :  └──────────────────────────┘     │
    │  :... margin width                   │
    └──────────────────────────────────────┘

    The reference domain must fit within a hemisphere.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset to crop.
    ds_reference : xarray.Dataset
        The reference dataset from which to calculate the convex hull boundary.
    grid_index_dim : str, optional
        The name of the grid index dimension in `ds` and `ds_reference`.
    margin_thickness : float, optional
        The thickness of the margin to apply to the convex hull boundary in
        degrees. Points within this margin will be included in the output.
    """
    if margin_thickness == 0.0:
        if not include_interior_points:
            raise Exception(
                "With no margin and exclude_interior=False, all points would be excluded."
            )
        da_mask = create_convex_hull_mask(ds=ds, ds_reference=ds_reference)
    else:
        max_dist_radians = margin_thickness * np.pi / 180.0
        da_min_dist_to_ref, da_ch_mask = distance_to_convex_hull_boundary(
            ds,
            ds_reference,
            grid_index_dim=grid_index_dim,
            include_convex_hull_mask=True,
            max_distance=max_dist_radians,
        )

        da_boundary_mask = da_min_dist_to_ref < max_dist_radians

        if not include_interior_points:
            da_mask = da_boundary_mask
        else:
            da_interior_points = da_ch_mask.where(da_ch_mask, drop=True)
            da_mask = xr.concat(
                [da_interior_points, da_boundary_mask], dim="grid_index"
            )

    # it is unclear if there is a bug in xr.Dataset.where(), but its default
    # behaviour seems to be broadcast (i.e. add) the dimensions of the mask to
    # any data variables that don't have those dimensions already. We only want
    # to mask the variables that share dimension(s) with the mask (i.e. have
    # the `grid_index` dimension), so we drop the other variables before
    # applying the mask.
    ds_cropped = _mask_with_common_dim(da_mask=da_mask, ds=ds)

    if return_mask:
        return ds_cropped, da_mask

    return ds_cropped
