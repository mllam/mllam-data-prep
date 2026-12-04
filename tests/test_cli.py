import tempfile
from pathlib import Path

import pytest
import xarray as xr

from mllam_data_prep.cli import call


@pytest.mark.parametrize("args", [["example.danra.yaml"]])
def test_call(args):
    with tempfile.TemporaryDirectory(suffix=".zarr") as tmpdir:
        args.extend(["--output", tmpdir])
        call(args)
        _ = xr.open_zarr(tmpdir)


# file that is only present at the root of a zarr store of the given format
ZARR_FORMAT_ROOT_FILES = {2: ".zgroup", 3: "zarr.json"}


@pytest.mark.parametrize("zarr_format", [None, 2, 3])
def test_call_zarr_format(zarr_format):
    expected_format = 3 if zarr_format is None else zarr_format
    with tempfile.TemporaryDirectory(suffix=".zarr") as tmpdir:
        args = ["example.danra.yaml", "--output", tmpdir]
        if zarr_format is not None:
            args.extend(["--zarr-format", str(zarr_format)])
        call(args)
        for fmt, root_file in ZARR_FORMAT_ROOT_FILES.items():
            assert (Path(tmpdir) / root_file).exists() == (fmt == expected_format)
        _ = xr.open_zarr(tmpdir)


def test_call_invalid_zarr_format():
    with pytest.raises(SystemExit):
        call(["example.danra.yaml", "--zarr-format", "4"])
