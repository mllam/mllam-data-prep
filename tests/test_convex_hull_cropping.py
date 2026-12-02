import copy
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest
import spherical_geometry as sg
import xarray as xr
from spherical_geometry.polygon import SphericalPolygon

import mllam_data_prep as mdp
import mllam_data_prep.config as mdp_config
import tests.data as testdata
from mllam_data_prep.ops import cropping


def test_create_convex_hull_mask():
    tmpdir = tempfile.TemporaryDirectory()
    domain_size = 500 * 1.0e3  # length and width of domain in meters
    N = 200
    config_lam = testdata.create_input_datasets_and_config(
        identifier="lam",
        data_categories=["state"],
        tmpdir=tmpdir,
        xlim=[-domain_size / 2.0, domain_size / 2.0],
        ylim=[-domain_size / 2.0, domain_size / 2.0],
        nx=N,
        ny=N,
        add_latlon=True,
    )
    # make the global domain twice as large as the LAM domain so that the lam
    # domain is contained within the global domain
    config_global = testdata.create_input_datasets_and_config(
        identifier="global",
        data_categories=["state"],
        tmpdir=tmpdir,
        xlim=[-domain_size, domain_size],
        ylim=[-domain_size, domain_size],
        add_latlon=True,
        nx=N // 2,
        ny=N // 2,
    )

    ds_lam = mdp.create_dataset(config=config_lam)
    ds_global = mdp.create_dataset(config=config_global)

    da_ch_mask, ds_ch_latlons = cropping.create_convex_hull_mask(
        ds=ds_global, ds_reference=ds_lam
    )

    # just check that some of the points make up the convex hull for now
    # (this doesn't check that the convex hull is correct of course...)
    assert 0 < ds_ch_latlons.grid_index_ref.size < ds_lam.grid_index.size

    # Given that the outer domain is 4x larger than the inner domain and the
    # inner domain sits completely within the outer domain, then approximately
    # 1/4 of the outer domain points should be within the convex hull of the
    # inner domain, and 3/4 outside.
    n_inside = da_ch_mask.where(da_ch_mask).count().values
    n_outside = da_ch_mask.where(~da_ch_mask).count().values
    np.testing.assert_almost_equal(n_inside / n_outside, 1.0 / 3.0, decimal=2)

    da_dist = cropping.distance_to_convex_hull_boundary(
        ds=ds_global, ds_reference=ds_lam
    )
    da_dist_unstacked = da_dist.set_index(grid_index=["x", "y"]).unstack("grid_index")

    # check that the distance decreases towards the middle of the domain in
    # both x and y directions
    da_dist_x = da_dist_unstacked.sel(y=0, method="nearest")
    da_dist_change = da_dist_x.diff("x").dropna("x")
    da_dist_x = da_dist_x.sel(x=da_dist_change.x)
    np.testing.assert_array_equal(np.sign(da_dist_change), np.sign(da_dist_x.x))

    da_dist_y = da_dist_unstacked.sel(x=0, method="nearest")
    da_dist_change = da_dist_y.diff("y").dropna("y")
    da_dist_y = da_dist_y.sel(y=da_dist_change.y)
    np.testing.assert_array_equal(np.sign(da_dist_change), np.sign(da_dist_y.y))

    da_convex_hull_margin_crop = cropping.crop_with_convex_hull(
        ds=ds_global,
        ds_reference=ds_lam,
        margin_thickness=2.0,
        include_interior_points=False,
    )

    # check that there are fewer points in this margin region
    n_points_margin_region = da_convex_hull_margin_crop.count()
    assert n_points_margin_region < n_outside


@pytest.mark.parametrize("include_interior_points", [True, False])
def test_create_cropped_dataset(include_interior_points):

    tmpdir = tempfile.TemporaryDirectory()
    d_len = 500 * 1.0e3  # length and width of domain in meters
    N = 50  # number of grid points in each direction
    config_lam = testdata.create_input_datasets_and_config(
        identifier="lam",
        data_categories=["state"],
        tmpdir=tmpdir,
        xlim=[-d_len / 2.0, d_len / 2.0],
        ylim=[-d_len / 2.0, d_len / 2.0],
        nx=N,
        ny=N,
        add_latlon=True,
    )
    # make the global domain twice as large as the LAM domain so that the lam
    # domain is contained within the global domain, but half the number of grid
    # points in each direction
    config_global = testdata.create_input_datasets_and_config(
        identifier="global",
        data_categories=["state"],
        tmpdir=tmpdir,
        xlim=[-d_len, d_len],
        ylim=[-d_len, d_len],
        nx=N // 2,
        ny=N // 2,
        add_latlon=True,
    )

    fp_lam_config = str(Path(tmpdir.name) / "lam_config.yml")
    config_lam.to_yaml_file(fp_lam_config)

    config_global.output.domain_cropping = mdp.config.ConvexHullCropping(
        margin_width_degrees=2.0,
        include_interior_points=include_interior_points,
        interior_dataset_config_path=fp_lam_config,
    )
    mdp.create_dataset(config=config_global)


def test_distance_to_convex_hull_boundary_asymmetric_domain():
    """
    Regression test for a bug where `_latlon_to_unit_sphere_xyz()` was called
    with latitude and longitude swapped inside `distance_to_convex_hull_boundary`.

    A square *in meters* domain (as used by `test_create_convex_hull_mask`
    above) doesn't reveal this clearly, since the local projection only
    distorts lat/lon spacing mildly. Here the LAM domain is instead made
    much wider in x than in y, so the resulting lat/lon domain is clearly
    asymmetric and the swapped-argument bug shows up as a large shift in the
    computed distances (verified against the pre-fix code: buggy range was
    ~0.012-30.2 degrees, fixed range is ~0.03-19.8 degrees for this domain).
    """
    tmpdir = tempfile.TemporaryDirectory()
    config_lam = testdata.create_input_datasets_and_config(
        identifier="lam",
        data_categories=["state"],
        tmpdir=tmpdir,
        xlim=[-2000e3, 2000e3],
        ylim=[-250e3, 250e3],
        nx=80,
        ny=10,
        add_latlon=True,
    )
    config_global = testdata.create_input_datasets_and_config(
        identifier="global",
        data_categories=["state"],
        tmpdir=tmpdir,
        xlim=[-4000e3, 4000e3],
        ylim=[-1000e3, 1000e3],
        nx=40,
        ny=20,
        add_latlon=True,
    )
    ds_lam = mdp.create_dataset(config=config_lam)
    ds_global = mdp.create_dataset(config=config_global)

    da_dist = cropping.distance_to_convex_hull_boundary(
        ds=ds_global, ds_reference=ds_lam
    )

    assert not np.isnan(da_dist.values).any()
    dist_deg = np.degrees(da_dist.values)
    # with the swapped-argument bug these bounds are violated (max ~30.2
    # degrees, min ~0.012 degrees for this exact domain)
    assert dist_deg.max() < 25.0
    assert dist_deg.min() > 0.02


def test_crop_era5_with_generated_lam_domain():
    """
    Test cropping an ERA5 dataset with a generated LAM domain to ensure that
    coordinates of ERA5 domain have been carried over into resulting dataset,
    i.e. the same variables should be present whether the domain is cropped or
    not.
    """

    era5_config = mdp_config.Config(
        schema_version="v0.5.0",
        dataset_version="v1.0.0",
        output=mdp_config.Output(
            variables=dict(
                state=["time", "grid_index", "state_feature"],
            ),
            coord_ranges=dict(
                time=mdp_config.Range(
                    start="1990-09-03T00:00", end="1990-09-09T00:00", step="PT6H"
                )
            ),
            chunking=dict(time=1),
        ),
        inputs={
            "era_height_levels": mdp_config.InputDataset(
                path="simplecache::gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr",
                dims=["time", "longitude", "latitude", "level"],
                variables={
                    "u_component_of_wind": dict(
                        level=mdp_config.ValueSelection(values=[1000], units="hPa")
                    )
                },
                dim_mapping={
                    "time": mdp_config.DimMapping(method="rename", dim="time"),
                    "state_feature": mdp_config.DimMapping(
                        method="stack_variables_by_var_name",
                        dims=["level"],
                        name_format="{var_name}{level}hPa",
                    ),
                    "grid_index": mdp_config.DimMapping(
                        method="stack", dims=["longitude", "latitude"]
                    ),
                },
                target_output_variable="state",
            )
        },
    )

    # create uncropped dataset
    ds_uncropped = mdp.create_dataset(config=era5_config)

    tmpdir = tempfile.TemporaryDirectory()

    lam_config = testdata.create_input_datasets_and_config(
        identifier="danra_lam",
        data_categories=["state"],
        tmpdir=tmpdir,
        xlim=[-2.0, 2.0],
        ylim=[-2.0, 2.0],
        nx=50,
        ny=50,
        add_latlon=True,
    )
    # save the LAM config to a temporary file
    lam_config_path = Path(tmpdir.name) / "danra_lam_config.yaml"
    lam_config.to_yaml_file(lam_config_path)

    # create cropped dataset
    era5_config_cropped = copy.deepcopy(era5_config)
    era5_config_cropped.output.domain_cropping = mdp_config.ConvexHullCropping(
        margin_width_degrees=10,
        interior_dataset_config_path=lam_config_path.as_posix(),
    )

    ds_cropped = mdp.create_dataset(config=era5_config_cropped)

    # check that the cropped dataset has the same variables and coordinates as
    # the uncropped one, allowing for fewer grid points
    for var in ds_uncropped.data_vars:
        assert var in ds_cropped.data_vars
        for coord in ds_uncropped[var].coords:
            assert coord in ds_cropped[var].coords


def _reference_convex_hull_mask(lon, lat, lon_ref, lat_ref):
    """
    Reference implementation of the convex hull mask, testing each point
    individually with `spherical_geometry`'s `SphericalPolygon.contains_lonlat`.
    """
    xyz_ref = np.stack(sg.vector.lonlat_to_vector(lon_ref, lat_ref), axis=-1)
    hull = SphericalPolygon.convex_hull(xyz_ref)
    return np.array([hull.contains_lonlat(lo, la) for lo, la in zip(lon, lat)])


def _reference_shortest_distance_to_arc(point, arc_start, arc_end):
    """
    Reference (unvectorized) distance from points to a single arc, as
    implemented before vectorizing over arcs.
    """
    normal = np.cross(arc_start, arc_end)
    normal = normal / np.linalg.norm(normal)
    projection = point - np.dot(point, normal)[:, None] * normal
    projected = projection / np.linalg.norm(projection, axis=1)[:, None]
    angle_to_projection = np.arccos(np.clip(np.sum(point * projected, axis=1), -1, 1))
    is_between = (np.dot(np.cross(arc_start, projected), normal) >= 0) & (
        np.dot(np.cross(projected, arc_end), normal) >= 0
    )
    dist_start = np.arccos(np.clip(np.dot(point, arc_start), -1, 1))
    dist_end = np.arccos(np.clip(np.dot(point, arc_end), -1, 1))
    return np.where(is_between, angle_to_projection, np.minimum(dist_start, dist_end))


def _random_lam_and_outer_points(rng):
    """
    Create a random regional (LAM) lat/lon grid somewhere on the globe and a
    set of points around it (plus some anywhere on the globe).
    """
    lon0, lat0 = rng.uniform(-180, 180), rng.uniform(-70, 70)
    width, height = rng.uniform(1, 40), rng.uniform(1, 30)
    lon_ref, lat_ref = np.meshgrid(
        np.linspace(lon0 - width / 2, lon0 + width / 2, 15),
        np.linspace(lat0 - height / 2, lat0 + height / 2, 12),
    )
    lon_ref = lon_ref + rng.normal(0, 0.05, lon_ref.shape)

    n_near, n_global = 1500, 300
    lon = np.concatenate(
        [lon0 + rng.uniform(-width, width, n_near), rng.uniform(-180, 180, n_global)]
    )
    lat = np.concatenate(
        [
            np.clip(lat0 + rng.uniform(-height, height, n_near), -90, 90),
            rng.uniform(-90, 90, n_global),
        ]
    )

    def _as_dataset(lon, lat):
        return xr.Dataset(
            coords=dict(
                grid_index=np.arange(lon.size),
                lon=("grid_index", lon.ravel()),
                lat=("grid_index", lat.ravel()),
            )
        )

    return _as_dataset(lon_ref, lat_ref), _as_dataset(lon, lat)


@pytest.mark.parametrize("seed", range(5))
def test_vectorized_cropping_matches_reference(seed):
    """
    Check that the vectorized convex hull mask and distance calculation give
    the same results as the per-point / per-arc reference implementation on
    random domains.
    """
    rng = np.random.default_rng(seed)
    ds_ref, ds = _random_lam_and_outer_points(rng)

    da_ch_mask, ds_ch_latlons = cropping.create_convex_hull_mask(
        ds=ds, ds_reference=ds_ref.rename(grid_index="grid_index_ref")
    )
    mask_reference = _reference_convex_hull_mask(
        ds.lon.values, ds.lat.values, ds_ref.lon.values, ds_ref.lat.values
    )
    np.testing.assert_array_equal(da_ch_mask.values, mask_reference)

    # reference distances: loop over the arcs of the (closed) convex hull ring,
    # skipping the zero-length arc that closes the ring
    hull_xyz = np.stack(
        sg.vector.lonlat_to_vector(ds_ch_latlons.lon, ds_ch_latlons.lat), axis=-1
    )
    exterior = ~mask_reference
    xyz = np.stack(
        sg.vector.lonlat_to_vector(ds.lon.values[exterior], ds.lat.values[exterior]),
        axis=-1,
    )
    dist_reference = np.stack(
        [
            _reference_shortest_distance_to_arc(xyz, a, b)
            for a, b in zip(hull_xyz[:-1], hull_xyz[1:])
            if not np.allclose(a, b)
        ]
    ).min(axis=0)

    da_dist = cropping.distance_to_convex_hull_boundary(ds=ds, ds_reference=ds_ref)
    np.testing.assert_array_equal(
        da_dist.grid_index.values, ds.grid_index.values[exterior]
    )
    np.testing.assert_allclose(da_dist.values, dist_reference, rtol=0, atol=1e-9)

    # with `max_distance` points further away may be skipped (set to inf), but
    # all points within `max_distance` must keep their exact distance
    max_distance = np.deg2rad(rng.uniform(0.5, 5.0))
    da_dist_filtered = cropping.distance_to_convex_hull_boundary(
        ds=ds, ds_reference=ds_ref, max_distance=max_distance
    )
    within = dist_reference < max_distance
    np.testing.assert_allclose(
        da_dist_filtered.values[within], dist_reference[within], rtol=0, atol=1e-9
    )
    assert np.all(da_dist_filtered.values[~within] >= max_distance - 1e-9)


def test_shortest_distance_to_arc_vectorized_and_degenerate():
    """
    `shortest_distance_to_arc` accepts either a single arc or many arcs, and
    treats arcs with identical endpoints as a single point.
    """
    rng = np.random.default_rng(42)
    points = rng.normal(size=(100, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    starts = rng.normal(size=(7, 3))
    starts /= np.linalg.norm(starts, axis=1, keepdims=True)
    ends = rng.normal(size=(7, 3))
    ends /= np.linalg.norm(ends, axis=1, keepdims=True)

    dist_all = cropping.shortest_distance_to_arc(points, starts, ends)
    assert dist_all.shape == (100, 7)
    for i in range(7):
        dist_single = cropping.shortest_distance_to_arc(points, starts[i], ends[i])
        assert dist_single.shape == (100,)
        np.testing.assert_allclose(dist_all[:, i], dist_single)
        np.testing.assert_allclose(
            dist_single,
            _reference_shortest_distance_to_arc(points, starts[i], ends[i]),
            rtol=0,
            atol=1e-9,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dist_degenerate = cropping.shortest_distance_to_arc(
            points, starts[0], starts[0]
        )
    np.testing.assert_allclose(
        dist_degenerate, np.arccos(np.clip(points @ starts[0], -1, 1))
    )


def test_convex_hull_mask_requires_hemisphere():
    """
    A reference domain that doesn't fit within a hemisphere raises an error.
    """
    lon_ref, lat_ref = np.meshgrid(np.linspace(-170, 170, 20), np.linspace(-60, 60, 10))
    ds_ref = xr.Dataset(
        coords=dict(
            grid_index_ref=np.arange(lon_ref.size),
            lon=("grid_index_ref", lon_ref.ravel()),
            lat=("grid_index_ref", lat_ref.ravel()),
        )
    )
    ds = xr.Dataset(
        coords=dict(
            grid_index=np.arange(3),
            lon=("grid_index", [0.0, 10.0, 20.0]),
            lat=("grid_index", [0.0, 10.0, 20.0]),
        )
    )
    with pytest.raises(ValueError, match="hemisphere"):
        cropping.create_convex_hull_mask(ds=ds, ds_reference=ds_ref)
