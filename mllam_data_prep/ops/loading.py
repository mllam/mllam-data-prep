import xarray as xr


def load_input_dataset(fp, open_with=None):
    """
    Load an input dataset using the configured Xarray loading method.

    Parameters
    ----------
    fp : str
        Path or glob pattern to the source dataset.
    open_with : Optional[Dict[str, Any]]
        Optional configuration containing:
        - method: Xarray loading method.
        - kwargs: Keyword arguments passed to that method.

    Returns
    -------
    ds : xr.Dataset
        Source dataset.
    """

    if open_with is not None:
        if not isinstance(open_with, dict):
            raise TypeError("'open_with' must be a dictionary.")

        unexpected_keys = set(open_with) - {"method", "kwargs"}
        if unexpected_keys:
            raise ValueError(
                f"Unsupported keys in 'open_with': {sorted(unexpected_keys)}"
            )

        method = open_with.get("method", "open_dataset")
        kwargs = open_with.get("kwargs", {})

        if not isinstance(method, str):
            raise TypeError("'method' in open_with must be a string.")

        if not isinstance(kwargs, dict):
            raise TypeError("The 'kwargs' field in open_with must be a dictionary.")

        if method.startswith("xr."):
            method = method[3:]

        available_methods = {
            "open_dataset": xr.open_dataset,
            "open_mfdataset": xr.open_mfdataset,
            "open_zarr": xr.open_zarr,
        }

        if method not in available_methods:
            raise ValueError(
                f"Unsupported loading method '{method}'. "
                f"Supported methods are: "
                f"{['xr.' + name for name in available_methods]}"
            )

        return available_methods[method](fp, **kwargs)

    # Preserve the original behavior for existing configurations.
    try:
        return xr.open_zarr(fp)
    except ValueError:
        return xr.open_dataset(fp)
