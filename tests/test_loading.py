import numpy as np
import pytest
import xarray as xr

from mllam_data_prep.config import OpenWith
from mllam_data_prep.ops.loading import load_input_dataset


def create_netcdf_file(path, timestamp, value):
    ds = xr.Dataset(
        {
            "temperature": (
                ("time", "latitude", "longitude"),
                np.full((1, 2, 2), value),
            )
        },
        coords={
            "time": [np.datetime64(timestamp)],
            "latitude": [10, 20],
            "longitude": [70, 80],
        },
    )
    ds.to_netcdf(path, engine="h5netcdf")


def test_open_dataset(tmp_path):
    path = tmp_path / "single.nc"
    create_netcdf_file(path, "2024-01-01", 10)

    ds = load_input_dataset(
        str(path),
        open_with=OpenWith(
            method="open_dataset",
            kwargs={"engine": "h5netcdf"},
        ),
    )

    try:
        assert "temperature" in ds
        assert ds.sizes["time"] == 1
    finally:
        ds.close()


def test_open_mfdataset(tmp_path):
    create_netcdf_file(tmp_path / "day1.nc", "2024-01-01", 10)
    create_netcdf_file(tmp_path / "day2.nc", "2024-01-02", 20)

    ds = load_input_dataset(
        str(tmp_path / "*.nc"),
        open_with=OpenWith(
            method="open_mfdataset",
            kwargs={
                "combine": "by_coords",
                "engine": "h5netcdf",
            },
        ),
    )

    try:
        assert ds.sizes["time"] == 2
        assert list(ds["temperature"].values[:, 0, 0]) == [10, 20]
    finally:
        ds.close()


def test_unsupported_loading_method():
    with pytest.raises(ValueError, match="Unsupported loading method"):
        OpenWith(method="invalid_method")


def test_open_with_must_be_openwith():
    with pytest.raises(TypeError, match="OpenWith"):
        load_input_dataset("unused.nc", open_with="open_dataset")


def test_open_with_method_must_be_string():
    with pytest.raises(TypeError, match="method"):
        OpenWith(method=123)


def test_open_with_kwargs_must_be_dictionary():
    with pytest.raises(TypeError, match="kwargs"):
        OpenWith(method="open_dataset", kwargs=[])


def test_open_dataset_method(tmp_path):
    path = tmp_path / "single.nc"
    create_netcdf_file(path, "2024-01-01", 10)

    ds = load_input_dataset(
        str(path),
        open_with=OpenWith(
            method="open_dataset",
            kwargs={"engine": "h5netcdf"},
        ),
    )

    try:
        assert ds.sizes["time"] == 1
    finally:
        ds.close()


def test_legacy_loading_falls_back_to_open_dataset(monkeypatch):
    expected_ds = xr.Dataset()
    calls = []

    def mock_open_zarr(fp):
        calls.append(("zarr", fp))
        raise ValueError("Not a Zarr dataset")

    def mock_open_dataset(fp):
        calls.append(("netcdf", fp))
        return expected_ds

    monkeypatch.setattr(xr, "open_zarr", mock_open_zarr)
    monkeypatch.setattr(xr, "open_dataset", mock_open_dataset)

    ds = load_input_dataset("legacy.nc")

    assert ds is expected_ds
    assert calls == [
        ("zarr", "legacy.nc"),
        ("netcdf", "legacy.nc"),
    ]


def test_open_zarr(monkeypatch):
    expected_ds = xr.Dataset()
    calls = []

    def mock_open_zarr(fp, **kwargs):
        calls.append((fp, kwargs))
        return expected_ds

    monkeypatch.setattr(xr, "open_zarr", mock_open_zarr)

    ds = load_input_dataset(
        "sample.zarr",
        open_with=OpenWith(
            method="open_zarr",
            kwargs={"consolidated": True},
        ),
    )

    assert ds is expected_ds
    assert calls == [
        ("sample.zarr", {"consolidated": True}),
    ]
