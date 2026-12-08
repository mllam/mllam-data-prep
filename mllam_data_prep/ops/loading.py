import xarray as xr

from mllam_data_prep.config import OpenWith


def load_input_dataset(fp, open_with=None):
    """
    Load an input dataset using the configured Xarray loading method.

    Parameters
    ----------
    fp : str
        Path or glob pattern to the source dataset.
    open_with : Optional[OpenWith]
        Optional typed configuration specifying the Xarray loading method
        and keyword arguments.

    Returns
    -------
    ds : xr.Dataset
        Source dataset.
    """

    if open_with is not None:
        if not isinstance(open_with, OpenWith):
            raise TypeError("'open_with' must be an OpenWith instance.")

        method = open_with.method
        kwargs = open_with.kwargs

        available_methods = {
            "open_dataset": xr.open_dataset,
            "open_mfdataset": xr.open_mfdataset,
            "open_zarr": xr.open_zarr,
        }

        return available_methods[method](fp, **kwargs)

    # Preserve the original behavior for existing configurations.
    try:
        return xr.open_zarr(fp)
    except ValueError:
        return xr.open_dataset(fp)
