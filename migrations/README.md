# Migrations

Some bugs in mllam-data-prep produced wrong values in datasets that people have
already created. Upgrading mllam-data-prep fixes new datasets, but not the ones
already on disk. This folder holds scripts that check whether an existing
dataset is affected and, where that is possible without the original source
data, repair it in place. Each section below says which datasets are affected
and what to do about them.

The scripts are standalone. Each declares its own dependencies
([PEP 723](https://peps.python.org/pep-0723/)), so it runs without installing
mllam-data-prep:

```bash
uv run migrations/<script>.py path/to/dataset.zarr
```

Without `uv`, install the packages listed at the top of the script and run it
with `python`. Every script only reports by default and changes nothing until
you pass `--write`. Scripts that write record what they changed in the
dataset's `mdp_migrations` attribute.

## Statistics computed on wrongly differenced data ([#111](https://github.com/mllam/mllam-data-prep/pull/111))

**Affected:** datasets whose `compute_statistics.ops` contains a `diff_*` op
followed by any other op, created with mllam-data-prep v0.7.0 or earlier. With
the common `ops: [mean, std, diff_mean, diff_std]`, `diff_std` was computed as
`std(diff(diff(x)))` instead of `std(diff(x))`. In general every op listed after
a `diff_*` op was computed on data that had been differenced one time too many.

**Effect on models:** neural-lam uses `diff_mean` and `diff_std` to rescale the
predicted state increments, so models trained on an affected dataset learned
with the wrong scaling. neural-lam reads these statistics from the dataset
each time a model is built, not from the checkpoint. So repairing a dataset
also changes how existing checkpoints trained on it behave. Keep a copy of the
unrepaired dataset if you need to reproduce those models, and retrain on the
repaired one. See neural-lam's `migrations/README.md` for details.

**What to do:** run [`fix_diff_stats_pr111.py`](fix_diff_stats_pr111.py):

```bash
uv run migrations/fix_diff_stats_pr111.py path/to/dataset.zarr          # report
uv run migrations/fix_diff_stats_pr111.py path/to/dataset.zarr --write  # repair
```

The script reads the `ops` order from the config stored in the dataset. It
recomputes each affected statistic from the stored data, and overwrites it only
if the stored value matches what the buggy code would have produced. It does
not go by the `mdp_version` attribute, because a dataset built from `main`
before the next release reports the same version whether or not it contains the
fix. Statistics it cannot verify or that the bug never wrote are reported, and
the script exits with code 1. This happens for datasets created with
`output.domain_cropping`, whose statistics are computed before cropping and so
cannot be reproduced from the stored data. Recreate those datasets with a
version of mllam-data-prep that includes #111.

## Wrong boundary margin when cropping with a convex hull ([#116](https://github.com/mllam/mllam-data-prep/pull/116))

**Affected:** datasets created with `output.domain_cropping` and
`margin_width_degrees > 0` (typically boundary forcing such as ERA5 cropped
around a limited-area domain), created with mllam-data-prep v0.7.0 or earlier.
Latitude and longitude were swapped when computing the distance to the convex
hull, so grid points were wrongly included or left out of the margin, most
noticeably for domains that are not square in lat/lon.

**What to do:** there is no repair script, because the points that were cropped
away are not in the dataset. Recreate the dataset with a version of
mllam-data-prep that includes #116. The set of boundary grid points will change,
so anything derived from the old boundary dataset (statistics, models trained
with it as input) has to be recreated as well.

To see whether a dataset used a margin:

```python
import xarray as xr, yaml

config = yaml.safe_load(xr.open_zarr("path/to/dataset.zarr").attrs["creation_config"])
print(config["output"].get("domain-cropping"))
```
