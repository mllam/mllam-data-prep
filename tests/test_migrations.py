"""
Tests for the scripts in `migrations/`, which repair datasets written by older
versions of mllam-data-prep.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

MIGRATIONS_DIR = Path(__file__).parent.parent / "migrations"


def _load_migration(name):
    spec = importlib.util.spec_from_file_location(name, MIGRATIONS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fix_diff_stats = _load_migration("fix_diff_stats_pr111")

STAT_DIMS = ["time", "grid_index"]
SPLIT = dict(start="2000-01-01T00:00", end="2000-01-03T00:00")


def _buggy_calc_stats(ds, ops, dims, splitting_dim):
    """`calc_stats` as it was before #111: `ds` is overwritten by each diff op."""
    stats = {}
    for op_split in ops:
        if op_split.startswith("diff_"):
            op = op_split[len("diff_") :]
            vars_to_keep = [v for v in ds.data_vars if splitting_dim in ds[v].dims]
            ds = ds[vars_to_keep].diff(dim=splitting_dim)
        else:
            op = op_split
        stats[op_split] = getattr(ds, op)(dim=dims)
    return stats


def _correct_stat(da, op):
    if op.startswith("diff_"):
        return getattr(da.diff(dim="time"), op[len("diff_") :])(dim=STAT_DIMS)
    return getattr(da, op)(dim=STAT_DIMS)


def _make_buggy_dataset(fp_zarr, ops):
    """Write a dataset laid out like mllam-data-prep output, with buggy stats."""
    rng = np.random.default_rng(0)
    nt, ngrid = 20, 6
    times = pd.date_range("2000-01-01", periods=nt, freq="3h")
    # a random walk, so that 1st and 2nd order differences differ clearly
    state = rng.normal(size=(nt, ngrid, 2)).cumsum(axis=0).astype("float32")
    ds = xr.Dataset(
        dict(
            state=(("time", "grid_index", "state_feature"), state),
            static=(("grid_index", "static_feature"), rng.normal(size=(ngrid, 1))),
        ),
        coords=dict(
            time=times,
            grid_index=np.arange(ngrid),
            state_feature=["t", "u"],
            static_feature=["topography"],
        ),
    )
    ds_split = ds.sel(time=slice(SPLIT["start"], SPLIT["end"]))
    stats = _buggy_calc_stats(ds_split, ops, STAT_DIMS, "time")
    for op, ds_stat in stats.items():
        for var_name, da in ds_stat.items():
            ds[f"{var_name}__train__{op}"] = da

    config = {
        "schema-version": "v0.5.0",
        "output": {
            "variables": {
                "state": ["time", "grid_index", "state_feature"],
                "static": ["grid_index", "static_feature"],
            },
            "splitting": {
                "dim": "time",
                "splits": {
                    "train": dict(
                        **SPLIT,
                        **{"compute-statistics": dict(ops=ops, dims=STAT_DIMS)},
                    )
                },
            },
        },
    }
    ds.attrs = dict(mdp_version="v0.7.0", creation_config=yaml.dump(config))
    ds.to_zarr(fp_zarr, consolidated=True)
    return ds


@pytest.mark.parametrize(
    "ops, expected",
    [
        (["mean", "std", "diff_mean", "diff_std"], {"diff_std": (2, 1)}),
        (["mean", "std"], {}),
        (["diff_mean"], {}),
        (
            ["diff_std", "diff_mean", "mean"],
            {"diff_mean": (2, 1), "mean": (2, 0)},
        ),
    ],
)
def test_affected_ops(ops, expected):
    assert fix_diff_stats.affected_ops(ops) == expected


@pytest.mark.parametrize(
    "ops, exit_code",
    [
        (["mean", "std", "diff_mean", "diff_std"], 0),
        # `static__train__std` was never written, which is reported with exit code 1
        (["diff_mean", "diff_std", "std"], 1),
    ],
)
def test_fix_diff_stats_repairs_dataset(tmp_path, ops, exit_code):
    fp = str(tmp_path / "ds.zarr")
    ds_orig = _make_buggy_dataset(fp, ops)
    ds_split = ds_orig.state.sel(time=slice(SPLIT["start"], SPLIT["end"]))
    affected = fix_diff_stats.affected_ops(ops)
    assert affected

    # report only: nothing must change on disk
    assert fix_diff_stats.run(fp, write=False) == exit_code
    xr.testing.assert_identical(xr.open_zarr(fp).load(), ds_orig)

    assert fix_diff_stats.run(fp, write=True) == exit_code
    ds_fixed = xr.open_zarr(fp)
    for op in ops:
        np.testing.assert_allclose(
            ds_fixed[f"state__train__{op}"].values,
            _correct_stat(ds_split, op).values,
            rtol=1e-6,
        )
    # statistics that were not affected, and the data itself, are untouched
    for var_name in ds_orig.data_vars:
        if not any(var_name == f"state__train__{op}" for op in affected):
            np.testing.assert_array_equal(
                ds_fixed[var_name].values, ds_orig[var_name].values
            )
    # the original attributes are kept and the repair is recorded
    assert ds_fixed.attrs["creation_config"] == ds_orig.attrs["creation_config"]
    assert ds_fixed.attrs["mdp_migrations"][0]["patched_variables"] == sorted(
        f"state__train__{op}" for op in affected
    )

    # running again finds nothing to do
    results, missing = fix_diff_stats.inspect_dataset(xr.open_zarr(fp))
    assert all(r.status == fix_diff_stats.STATUS_OK for r in results)


def test_fix_diff_stats_reports_missing_stats(tmp_path):
    # with a plain op after a diff op, the buggy code dropped `static` entirely
    fp = str(tmp_path / "ds.zarr")
    _make_buggy_dataset(fp, ["diff_mean", "std"])
    _, missing = fix_diff_stats.inspect_dataset(xr.open_zarr(fp))
    assert missing == ["static__train__std"]
    assert fix_diff_stats.run(fp, write=True) == 1


def test_fix_diff_stats_leaves_unverifiable_stats_alone(tmp_path):
    # a stored value that matches neither the buggy nor the correct value (as
    # for a cropped dataset) must not be overwritten
    fp = str(tmp_path / "ds.zarr")
    ds_orig = _make_buggy_dataset(fp, ["mean", "std", "diff_mean", "diff_std"])
    ds_orig["state__train__diff_std"] = ds_orig["state__train__diff_std"] * 1.5
    ds_orig[["state__train__diff_std"]].to_zarr(fp, mode="a")
    stored = xr.open_zarr(fp)["state__train__diff_std"].values

    assert fix_diff_stats.run(fp, write=True) == 1
    np.testing.assert_array_equal(
        xr.open_zarr(fp)["state__train__diff_std"].values, stored
    )
