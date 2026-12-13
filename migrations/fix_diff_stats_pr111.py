#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "dask>=2024.2.1",
#   "numpy",
#   "pyyaml>=6.0.1",
#   "xarray>=2024.2.0",
#   "zarr>=2.17.0",
# ]
# ///
"""
Repair statistics in mllam-data-prep datasets affected by the `calc_stats`
mutation bug (https://github.com/mllam/mllam-data-prep/pull/111, issue #102).

The bug
-------
Before #111, `calc_stats` replaced the dataset with `ds.diff(dim=split_dim)`
each time it reached a `diff_*` op, and kept using that differenced dataset for
every op that came after it. So the n-th `diff_*` op was computed on n-th order
differences, and any plain op (`mean`, `std`, ...) listed after a `diff_*` op
was computed on differences instead of on the data itself. With the common
`ops: [mean, std, diff_mean, diff_std]`, `diff_std` was `std(diff(diff(x)))`
rather than `std(diff(x))`.

What this script does
---------------------
1. Reads the `creation_config` the dataset was written with, to get the
   splitting dimension, the time range of each split and, most importantly,
   the exact order of `ops`. From the order it works out which statistics
   were computed on wrongly differenced data. It does not rely on the
   `mdp_version` attribute: a dataset built from an unreleased `main` reports
   the same version whether or not it contains the fix.
2. Recomputes each affected statistic from the data stored in the dataset,
   both the way the buggy code did and the correct way, and compares both
   with the stored value:
     - stored == correct  -> already fine, nothing to do
     - stored == buggy    -> affected, will be patched
     - neither            -> cannot be verified, left alone (see below)
3. With `--write`, overwrites only the affected `<var>__<split>__<op>`
   statistics variables in place and records the repair in the dataset's
   `mdp_migrations` attribute. No other variable is touched. Without
   `--write` (the default) nothing is modified.

A statistic that matches neither value cannot be repaired from the dataset
alone. The usual cause is domain cropping (`output.domain_cropping`): the
statistics are computed before cropping, so they cannot be reproduced from the
cropped data that is stored. Recreate such datasets with a version of
mllam-data-prep that includes #111.

Usage
-----
    # report only (default, nothing is written)
    uv run fix_diff_stats_pr111.py path/to/dataset.zarr

    # patch the affected statistics in place
    uv run fix_diff_stats_pr111.py path/to/dataset.zarr --write

The script is safe to run more than once: after patching, every statistic is
reported as already correct.

Models trained with the wrong statistics (e.g. neural-lam, which rescales
predicted state increments with `diff_mean`/`diff_std`) used the wrong
normalisation. neural-lam reads these statistics from the dataset whenever a
model is built, not from the checkpoint, so patching a dataset also changes how
existing checkpoints trained on it behave. Copy the dataset first if you need to
reproduce those models.
"""
import argparse
import datetime
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import xarray as xr
import yaml

MIGRATION_ID = "fix_diff_stats_pr111"

STATUS_OK = "ok"
STATUS_AFFECTED = "affected"
STATUS_UNVERIFIABLE = "unverifiable"


@dataclass
class StatResult:
    var_name: str
    split_name: str
    op: str
    buggy_diff_order: int
    correct_diff_order: int
    status: str
    max_rel_error: float
    correct_value: xr.DataArray


def _normalise_keys(obj: Any) -> Any:
    """`Config.to_yaml()` writes kebab-case keys; use snake_case throughout."""
    if isinstance(obj, dict):
        return {str(k).replace("-", "_"): _normalise_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalise_keys(v) for v in obj]
    return obj


def affected_ops(ops: List[str]) -> Dict[str, Tuple[int, int]]:
    """
    Return the ops whose result was changed by the bug, mapped to
    `(order of differencing the buggy code used, order it should have used)`.

    The buggy loop differenced `ds` once per `diff_*` op and never undid it,
    so every op saw the data differenced as many times as there had been
    `diff_*` ops up to and including itself.
    """
    result = {}
    n_diffs = 0
    for op in ops:
        is_diff = op.startswith("diff_")
        if is_diff:
            n_diffs += 1
        correct_order = 1 if is_diff else 0
        if n_diffs != correct_order:
            result[op] = (n_diffs, correct_order)
    return result


def _compute_stat(
    da: xr.DataArray, op: str, diff_order: int, dims: List[str], split_dim: str
) -> xr.DataArray:
    for _ in range(diff_order):
        da = da.diff(dim=split_dim)
    base_op = op[len("diff_") :] if op.startswith("diff_") else op
    return getattr(da, base_op)(dim=dims).compute()


def _max_rel_error(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.maximum(np.abs(b), np.finfo(np.float64).tiny)
    return float(np.max(np.abs(a - b) / denom)) if a.size else 0.0


def _close(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.allclose(a, b, rtol=1e-4, atol=1e-12, equal_nan=True))


def inspect_dataset(ds: xr.Dataset) -> Tuple[List[StatResult], List[str]]:
    """
    Find and check every statistic in `ds` that the bug could have changed.

    Returns the checked statistics, and the names of statistics that the buggy
    code never wrote: once `ds` had been differenced, variables without the
    splitting dimension were dropped from it, so plain ops listed after a
    `diff_*` op were not computed for them at all.
    """
    if "creation_config" not in ds.attrs:
        raise ValueError(
            "Dataset has no `creation_config` attribute (it was created with a "
            "very old mllam-data-prep), so the ops used to compute its statistics "
            "are unknown. Please recreate the dataset."
        )
    config = _normalise_keys(yaml.safe_load(ds.attrs["creation_config"]))
    splitting = (config.get("output") or {}).get("splitting")
    if not splitting:
        return [], []

    split_dim = splitting["dim"]
    results = []
    missing = []
    for split_name, split in (splitting.get("splits") or {}).items():
        stats_config = split.get("compute_statistics")
        if not stats_config:
            continue
        dims = stats_config["dims"]
        for op, (buggy_order, correct_order) in affected_ops(
            stats_config["ops"]
        ).items():
            suffix = f"__{split_name}__{op}"
            if correct_order == 0:
                for name in sorted(str(v) for v in ds.data_vars):
                    if (
                        "__" not in name
                        and split_dim not in ds[name].dims
                        and f"{name}{suffix}" not in ds
                        and name in (config["output"].get("variables") or {})
                    ):
                        missing.append(f"{name}{suffix}")
            for var_name in sorted(str(v) for v in ds.data_vars):
                if not var_name.endswith(suffix):
                    continue
                source_name = var_name[: -len(suffix)]
                if source_name not in ds or split_dim not in ds[source_name].dims:
                    continue
                da_split = ds[source_name].sel(
                    {split_dim: slice(split["start"], split["end"])}
                )
                stored = ds[var_name].compute()
                correct = _compute_stat(da_split, op, correct_order, dims, split_dim)
                buggy = _compute_stat(da_split, op, buggy_order, dims, split_dim)
                correct = correct.transpose(*stored.dims)
                buggy = buggy.transpose(*stored.dims)

                if _close(stored.values, correct.values):
                    status = STATUS_OK
                elif _close(stored.values, buggy.values):
                    status = STATUS_AFFECTED
                else:
                    status = STATUS_UNVERIFIABLE

                results.append(
                    StatResult(
                        var_name=var_name,
                        split_name=split_name,
                        op=op,
                        buggy_diff_order=buggy_order,
                        correct_diff_order=correct_order,
                        status=status,
                        max_rel_error=_max_rel_error(stored.values, correct.values),
                        correct_value=correct.astype(stored.dtype),
                    )
                )
    return results, missing


def _write_patch(zarr_path: str, results: List[StatResult]) -> None:
    """
    Write the corrected values into the existing zarr arrays.

    The arrays are written to directly rather than with `xr.Dataset.to_zarr`,
    because `to_zarr(mode="a")` replaces the dataset's root attributes (and
    with them `creation_config` and `mdp_version`). Writing into the existing
    arrays keeps all attributes, the encoding and the chunking unchanged.
    """
    import zarr

    group = zarr.open_group(zarr_path, mode="r+")
    for r in results:
        array = group[r.var_name]
        dims = array.attrs.get("_ARRAY_DIMENSIONS")
        values = r.correct_value
        if dims is not None:
            values = values.transpose(*dims)
        if values.shape != array.shape:
            raise ValueError(
                f"Shape of recomputed {r.var_name} {values.shape} does not match "
                f"the stored array {array.shape}"
            )
        array[...] = values.values

    history = list(group.attrs.get("mdp_migrations", []))
    history.append(
        dict(
            migration=MIGRATION_ID,
            applied_on=datetime.datetime.now().replace(microsecond=0).isoformat(),
            patched_variables=[r.var_name for r in results],
        )
    )
    group.attrs["mdp_migrations"] = history
    zarr.consolidate_metadata(zarr_path)


def run(zarr_path: str, write: bool = False) -> int:
    """Inspect (and with `write=True` repair) a dataset. Returns an exit code."""
    ds = xr.open_zarr(zarr_path)
    print(f"Dataset: {zarr_path}")
    print(f"Created with mllam-data-prep {ds.attrs.get('mdp_version', '(unknown)')}")

    results, missing = inspect_dataset(ds)
    if not results and not missing:
        print(
            "No statistics in this dataset could have been affected by the bug "
            "(no `ops` were computed after a `diff_*` op)."
        )
        return 0

    print()
    for r in results:
        if r.status == STATUS_OK:
            detail = "already correct"
        else:
            detail = (
                f"buggy code used order-{r.buggy_diff_order} differences instead of "
                f"order-{r.correct_diff_order}, stored value is off by up to "
                f"{r.max_rel_error:.1%}"
            )
        print(f"  [{r.status}] {r.var_name}: {detail}")
    for name in missing:
        print(f"  [missing] {name}: never written by the buggy code")
    print()

    affected = [r for r in results if r.status == STATUS_AFFECTED]
    unverifiable = [r for r in results if r.status == STATUS_UNVERIFIABLE]
    exit_code = 1 if (unverifiable or missing) else 0

    if unverifiable:
        print(
            f"{len(unverifiable)} statistic(s) match neither the correct nor the "
            "buggy value, so they cannot be repaired from the data in this "
            "dataset (usually because `output.domain_cropping` was used)."
        )
    if missing:
        print(
            f"{len(missing)} statistic(s) are missing and are not added by this "
            "script."
        )
    if unverifiable or missing:
        print(
            "Recreate the dataset with a mllam-data-prep version that includes "
            "#111 to get correct values for these."
        )

    if not affected:
        if exit_code == 0:
            print("All statistics are already correct. Nothing to do.")
        return exit_code

    if not write:
        print(
            f"{len(affected)} statistic(s) need repair. Nothing was written "
            "(report only). Re-run with --write to patch them in place."
        )
        return exit_code

    _write_patch(zarr_path, affected)
    patched = [r.var_name for r in affected]
    print(f"Patched {len(patched)} statistic(s): {', '.join(patched)}")
    return exit_code


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Check, and optionally repair in place, statistics in a "
            "mllam-data-prep dataset that were affected by the calc_stats "
            "mutation bug (mllam-data-prep #111)."
        )
    )
    parser.add_argument("zarr_path", help="path to the dataset (.zarr)")
    parser.add_argument(
        "--write",
        action="store_true",
        help="patch the affected statistics in place (default: report only)",
    )
    args = parser.parse_args(argv)
    sys.exit(run(args.zarr_path, write=args.write))


if __name__ == "__main__":
    main()
