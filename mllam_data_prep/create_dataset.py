import datetime
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Optional, Union

import numpy as np
import xarray as xr
import yaml
import zarr
from loguru import logger
from packaging.version import Version

from mllam_data_prep.ops import selection

from . import __version__
from .config import (
    Config,
    InvalidConfigException,
    UnsupportedMllamDataPrepVersion,
    find_config_differences,
)
from .ops.chunking import chunk_dataset
from .ops.cropping import crop_with_convex_hull
from .ops.derive_variable import derive_variable
from .ops.loading import load_input_dataset
from .ops.mapping import map_dims_and_variables
from .ops.missing_data import (
    apply_missing_data_strategy,
    calculate_missing_fraction,
    validate_missing_data_threshold,
)
from .ops.selection import select_by_kwargs
from .ops.statistics import calc_stats
from .ops.subsetting import extract_variable

if Version(zarr.__version__) >= Version("3"):
    from zarr.codecs import BloscCodec, BloscShuffle
else:
    from numcodecs import Blosc

# The config versions defined in SUPPORTED_CONFIG_VERSIONS are the ones currently supported.
# The `extra` field in the config that was added between v0.2.0 and v0.5.0 is optional, and
# the `derived_variables` field in the config added in v0.6.0 is also optional, so we can
# support v0.2.0, v0.5.0, and v0.6.0
SUPPORTED_CONFIG_VERSIONS = ["v0.2.0", "v0.5.0", "v0.6.0", "v0.8.0"]


def _check_dataset_attributes(ds, expected_attributes, dataset_name):
    # check that the dataset has the expected attributes with the expected values
    missing_attributes = set(expected_attributes.keys()) - set(ds.attrs.keys())
    if len(missing_attributes) > 0:
        raise ValueError(
            f"Dataset {dataset_name} is missing the following attributes: {missing_attributes}"
        )

    # check for attributes having the wrong value
    incorrect_attributes = {
        key: val for key, val in expected_attributes.items() if ds.attrs[key] != val
    }
    if len(incorrect_attributes) > 0:
        s_list = "\n".join(
            [
                f"{key}: {val} != {ds.attrs[key]}"
                for key, val in incorrect_attributes.items()
            ]
        )
        raise ValueError(
            f"Dataset {dataset_name} has the following incorrect attributes: {s_list}"
        )


def _merge_dataarrays_by_target(dataarrays_by_target):
    attrs_to_keep = ["source_dataset"]
    dataarrays = []
    for target, das in dataarrays_by_target.items():
        logger.info(f"Merging dataarrays for target variable `{target}`")
        concat_dim = None
        for da in das:
            d = da.attrs.get("variables_mapping_dim", None)
            if d is None:
                raise ValueError(
                    f"Dataarray for target {target} does not have the 'variables_mapping_dim' attribute"
                )
            if concat_dim is not None and d != concat_dim:
                raise ValueError(
                    f"Dataarrays for target {target} have different 'variables_mapping_dim' attributes: {d} != {concat_dim}"
                )
            concat_dim = d

        for da in das:
            for attr in attrs_to_keep:
                # create a aux coord for each attribute we want to keep
                # (for example the name of the source dataset)
                # so that we have this in the resulting dataset
                da.coords[f"{concat_dim}_{attr}"] = xr.DataArray(
                    [da.attrs.pop(attr)] * int(da[concat_dim].count()),
                    dims=[concat_dim],
                )

        da_target = xr.concat(das, dim=concat_dim)
        da_target.name = target
        dataarrays.append(da_target)

    # by doing a merge with join="exact" we make sure that the dataarrays
    # are aligned along the same dimensions, and that the coordinates are
    # the same for all dataarrays. Otherwise xarray will fill in with NaNs
    # for any missing coordinate values
    try:
        ds = xr.merge(dataarrays, join="exact")
    except ValueError as ex:
        if ex.args[0].startswith("cannot align objects with join='exact'"):

            def _summarize(da):
                dims = ", ".join([f"{k}: {v}" for k, v in da.sizes.items()])
                return f"{da.name} ({dims})\n{da.coords}"

            coord_summaries = "\n".join([_summarize(da) for da in dataarrays])
            raise InvalidConfigException(
                f"Couldn't merge together the dataarrays for all targets ({', '.join(dataarrays_by_target.keys())}). "
                "This is likely because the dataarrays have different dimensions or coordinates. "
                f"Dataarray coords:\n{coord_summaries}"
                "Maybe you need to give the 'feature' dimension a unique name for each target variable?"
            ) from ex
        else:
            raise ex
    return ds


def create_dataset(
    config: Config,
    config_dir: Optional[Path] = None,
):
    """
    Create a dataset from the input datasets specified in the config file.

    Parameters
    ----------
    config : Config
        The configuration object defining the input datasets and how to map them to the output dataset.

    Returns
    -------
    xr.Dataset
        The dataset created from the input datasets with a variable for each output
        as defined in the config file.
    """
    if not config.schema_version in SUPPORTED_CONFIG_VERSIONS:
        raise ValueError(
            f"Unsupported schema version {config.schema_version}. Only schema versions "
            f" {', '.join(SUPPORTED_CONFIG_VERSIONS)} are supported by mllam-data-prep "
            f"v{__version__}."
        )

    if Version(config.schema_version) < Version("v0.8.0") and any(
        input_config.missing_data is not None for input_config in config.inputs.values()
    ):
        raise ValueError(
            "The `missing_data` field requires config schema version v0.8.0 or newer. "
            "Please update the `schema_version` in your config."
        )

    if config.schema_version == "v0.2.0" and config.extra:
        raise ValueError(
            "Config schema version v0.2.0 does not support the `extra` field. Please "
            "update the schema version used in your config to v0.5.0."
        )

    # Parse the interior domain config early if domain cropping is enabled,
    # so that we can alert the user quickly if the config is invalid.
    ds_interior_domain = None
    interior_config_dir = None
    config_interior_domain = None

    if config.output.domain_cropping is not None:
        interior_config_path = Path(
            config.output.domain_cropping.interior_dataset_config_path
        )

        if not interior_config_path.is_absolute() and config_dir is not None:
            interior_config_path = config_dir / interior_config_path

        interior_config_path = interior_config_path.resolve()

        config_interior_domain = Config.from_yaml_file(file=interior_config_path)
        interior_config_dir = interior_config_path.parent
    output_config = config.output
    output_coord_ranges = output_config.coord_ranges
    chunking_config = config.output.chunking

    dataarrays_by_target = defaultdict(list)
    missing_masks_by_target = defaultdict(list)

    # Track retained sample coordinates for inputs using the drop strategy.
    drop_samples_by_dim = defaultdict(list)

    # Track the names of auxiliary mask variables so they can be
    # excluded from split-statistics calculations.
    missing_mask_variable_names = set()

    # A mask is generated for every input contributing to a target
    # whenever at least one input for that target requests one.
    targets_with_missing_mask = {
        input_config.target_output_variable
        for input_config in config.inputs.values()
        if input_config.missing_data is not None
        and input_config.missing_data.create_mask
    }

    for dataset_name, input_config in config.inputs.items():
        path = input_config.path
        selected_variables = input_config.variables
        derived_variables = input_config.derived_variables
        target_output_var = input_config.target_output_variable
        expected_input_attributes = input_config.attributes
        expected_input_var_dims = input_config.dims

        output_dims = output_config.variables[target_output_var]

        logger.info(f"Loading dataset {dataset_name} from {path}")

        try:
            ds_input = load_input_dataset(fp=path)
        except Exception as ex:
            raise Exception(f"Error loading dataset {dataset_name} from {path}") from ex

        if input_config.coord_ranges is not None:
            ds_input = selection.select_by_kwargs(ds_input, **input_config.coord_ranges)

        # Initialize the output dataset
        ds = xr.Dataset()
        ds.attrs.update(ds_input.attrs)

        if selected_variables:
            logger.info(f"Extracting selected variables from dataset {dataset_name}")

            if isinstance(selected_variables, dict):
                for var_name, coords_to_sample in selected_variables.items():
                    ds[var_name] = extract_variable(
                        ds=ds_input,
                        var_name=var_name,
                        coords_to_sample=coords_to_sample,
                    )

            elif isinstance(selected_variables, list):
                for var_name in selected_variables:
                    ds[var_name] = extract_variable(ds=ds_input, var_name=var_name)

            else:
                raise ValueError(
                    "The `variables` argument should be a list or a dictionary"
                )

        if derived_variables:
            logger.info(f"Deriving variables from {dataset_name}")

            for var_name, derived_variable in derived_variables.items():
                ds[var_name] = derive_variable(
                    ds=ds_input,
                    derived_variable=derived_variable,
                    chunking=chunking_config,
                    target_dims=expected_input_var_dims,
                )

        # Handle missing values after selected and derived variables
        # have been assembled, but before dimension and variable mapping.
        missing_data_config = input_config.missing_data

        drop_output_sample_dim = None

        if missing_data_config is not None and missing_data_config.strategy == "drop":
            sample_dim = missing_data_config.sample_dim

            sample_dim_mappings = [
                (output_dim, mapping)
                for output_dim, mapping in input_config.dim_mapping.items()
                if mapping.method == "rename" and mapping.dim == sample_dim
            ]

            if len(sample_dim_mappings) != 1:
                raise InvalidConfigException(
                    f"Input dataset '{dataset_name}': sample dimension "
                    f"'{sample_dim}' must map to exactly one output dimension "
                    "using the 'rename' method when strategy is 'drop'."
                )

            drop_output_sample_dim = sample_dim_mappings[0][0]

        create_target_mask = target_output_var in targets_with_missing_mask

        missing_mask = None

        if missing_data_config is not None:
            logger.info(
                f"Handling missing values in dataset {dataset_name} "
                f"using strategy '{missing_data_config.strategy}'"
            )

            if missing_data_config.max_nan_fraction is not None:
                threshold_ds = ds

                if output_coord_ranges is not None:
                    threshold_coord_ranges = {}

                    for output_dim, coord_range in output_coord_ranges.items():
                        mapping = input_config.dim_mapping.get(output_dim)

                        if mapping is not None and mapping.method == "rename":
                            threshold_coord_ranges[mapping.dim] = coord_range
                        elif output_dim in threshold_ds.coords:
                            threshold_coord_ranges[output_dim] = coord_range

                    if threshold_coord_ranges:
                        threshold_ds = select_by_kwargs(
                            threshold_ds,
                            **threshold_coord_ranges,
                        )

                missing_fractions = calculate_missing_fraction(
                    ds=threshold_ds,
                    scope=missing_data_config.threshold_scope,
                    sample_dim=missing_data_config.sample_dim,
                )

                validate_missing_data_threshold(
                    fractions=missing_fractions,
                    max_nan_fraction=missing_data_config.max_nan_fraction,
                )

            ds, missing_mask = apply_missing_data_strategy(
                ds=ds,
                strategy=missing_data_config.strategy,
                fill_value=missing_data_config.fill_value,
                sample_dim=missing_data_config.sample_dim,
                interpolation_dim=missing_data_config.interpolation_dim,
                create_mask=create_target_mask,
            )

        elif create_target_mask:
            missing_mask = ds.isnull()
        _check_dataset_attributes(
            ds=ds,
            expected_attributes=expected_input_attributes,
            dataset_name=dataset_name,
        )

        dim_mapping = input_config.dim_mapping
        logger.info(
            f"Mapping dimensions and variables for dataset {dataset_name} to {target_output_var}"
        )

        mapped_input_dims = set()

        for mapping in dim_mapping.values():
            if mapping.method == "rename":
                mapped_input_dims.add(mapping.dim)
            elif mapping.dims is not None:
                mapped_input_dims.update(mapping.dims)

        unmapped_input_dims = (
            {dim for variable in ds.data_vars.values() for dim in variable.dims}
            - mapped_input_dims
        )

        if unmapped_input_dims:
            raise InvalidConfigException(
                f"Input dataset '{dataset_name}' has dimensions "
                f"{unmapped_input_dims} without a corresponding dimension mapping."
            )

        try:
            da_target = map_dims_and_variables(
                ds=ds,
                dim_mapping=dim_mapping,
                expected_input_var_dims=expected_input_var_dims,
            )

        except Exception as ex:
            raise Exception(
                f"There was an issue stacking dimensions and variables to"
                f" produce variable {target_output_var} from dataset {dataset_name}"
            ) from ex
        mapped_dims = set(da_target.dims)
        expected_mapped_dims = set(input_config.dim_mapping)

        missing_input_dims = expected_mapped_dims - mapped_dims

        if missing_input_dims:
            raise InvalidConfigException(
                f"Input dataset '{dataset_name}' is missing expected output "
                f"dimensions {missing_input_dims} after mapping."
            )
        da_target.attrs["source_dataset"] = dataset_name

        # only need to do selection for the coordinates that the input dataset actually has
        if output_coord_ranges is not None:
            # Use a temporary dict to apply selection on coordinate ranges to avoid
            # modifying the original ranges given in the config. This is needed because
            # static features, for example, do not have a time dimension. Hence, the time
            # based selection returns an empty dictionary, which should not overwrite the
            # selection for the other variables.
            output_coord_ranges_tmp = {
                k: w for k, w in output_coord_ranges.items() if k in output_dims
            }

            da_target = select_by_kwargs(da_target, **output_coord_ranges_tmp)

        dataarrays_by_target[target_output_var].append(da_target)

        # Record retained output sample coordinates for this drop input.
        if drop_output_sample_dim is not None:
            if drop_output_sample_dim not in da_target.dims:
                raise InvalidConfigException(
                    f"Input dataset '{dataset_name}': mapped sample dimension "
                    f"'{drop_output_sample_dim}' is not present in the output "
                    "dataarray."
                )

            if drop_output_sample_dim not in da_target.coords:
                raise InvalidConfigException(
                    f"Input dataset '{dataset_name}': mapped sample dimension "
                    f"'{drop_output_sample_dim}' must have coordinate values "
                    "to use the 'drop' strategy with shared targets."
                )

            sample_index = da_target.get_index(drop_output_sample_dim)

            if not sample_index.is_unique:
                raise InvalidConfigException(
                    f"Input dataset '{dataset_name}': sample coordinates along "
                    f"dimension '{drop_output_sample_dim}' must be unique when "
                    "using the 'drop' strategy."
                )

            drop_samples_by_dim[drop_output_sample_dim].append(
                da_target[drop_output_sample_dim].values
            )

        # Map missing-data masks separately from model input variables.
        if missing_mask is not None:
            try:
                da_missing_mask = map_dims_and_variables(
                    ds=missing_mask,
                    dim_mapping=dim_mapping,
                    expected_input_var_dims=expected_input_var_dims,
                )

            except Exception as ex:
                raise Exception(
                    f"There was an issue mapping the missing-data mask "
                    f"for target {target_output_var} from dataset "
                    f"{dataset_name}"
                ) from ex

            da_missing_mask.attrs = {
                **da_missing_mask.attrs,
                "source_dataset": dataset_name,
            }

            if output_coord_ranges is not None:
                da_missing_mask = select_by_kwargs(
                    da_missing_mask,
                    **output_coord_ranges_tmp,
                )

            missing_masks_by_target[target_output_var].append(da_missing_mask)

    # Apply common sample selection to every target sharing a sample dimension.
    for sample_dim, sample_selections in drop_samples_by_dim.items():
        common_samples = sample_selections[0]

        for retained_samples in sample_selections[1:]:
            common_samples = common_samples[
                np.isin(common_samples, retained_samples)
            ]

        if len(common_samples) == 0:
            raise InvalidConfigException(
                f"Applying the 'drop' strategy to inputs contributing to "
                f"targets sharing dimension '{sample_dim}' would leave no "
                f"common samples."
            )

        # Align sample-dependent feature arrays across all targets.
        # Static arrays remain unchanged.
        for target, dataarrays in dataarrays_by_target.items():
            for index, da in enumerate(dataarrays):
                if sample_dim not in da.dims:
                    continue

                sample_index = da.get_index(sample_dim)

                if not sample_index.is_unique:
                    raise InvalidConfigException(
                        f"Input contributing to target '{target}' has duplicate "
                        f"sample coordinates along dimension '{sample_dim}'. "
                        "Sample coordinates must be unique when using the 'drop' "
                        "strategy with shared targets."
                    )

                missing_samples = common_samples[
                    ~np.isin(common_samples, sample_index.values)
                ]

                if len(missing_samples) > 0:
                    raise InvalidConfigException(
                        f"Input contributing to target '{target}' is missing "
                        f"sample coordinates required to align dimension "
                        f"'{sample_dim}' after applying the 'drop' strategy. "
                        f"Missing coordinates: {missing_samples.tolist()}."
                    )

                dataarrays_by_target[target][index] = da.sel(
                    {sample_dim: common_samples}
                )

        # Align sample-dependent masks across all targets.
        # Static masks remain unchanged.
        for target, masks in missing_masks_by_target.items():
            for index, da in enumerate(masks):
                if sample_dim not in da.dims:
                    continue

                mask_sample_index = da.get_index(sample_dim)

                if not mask_sample_index.is_unique:
                    raise InvalidConfigException(
                        f"Missing-data mask for target '{target}' has "
                        f"duplicate sample coordinates along dimension "
                        f"'{sample_dim}'."
                    )

                missing_mask_samples = common_samples[
                    ~np.isin(common_samples, mask_sample_index.values)
                ]

                if len(missing_mask_samples) > 0:
                    raise InvalidConfigException(
                        f"Missing-data mask for target '{target}' is missing "
                        f"sample coordinates required to align dimension "
                        f"'{sample_dim}' after applying the 'drop' strategy. "
                        f"Missing coordinates: "
                        f"{missing_mask_samples.tolist()}."
                    )

                missing_masks_by_target[target][index] = da.sel(
                    {sample_dim: common_samples}
                )


    # Check that the combined inputs provide all dimensions required
    # by each output target.
    for target, dataarrays in dataarrays_by_target.items():
        mapped_dims = set().union(*(set(da.dims) for da in dataarrays))
        required_dims = set(output_config.variables[target])
        missing_dims = required_dims - mapped_dims

        if missing_dims:
            raise ValueError(
                f"Missing dimension mapping for {missing_dims}"
                f" for output target {target}, please provide"
                " mappings for all output dimensions across its inputs"
            )

    # Merge all input datasets only after the input loop finishes.
    ds = _merge_dataarrays_by_target(dataarrays_by_target=dataarrays_by_target)

    # Merge missing-data masks separately so they never enter the model
    # feature stack. Ignore targets without generated masks.
    non_empty_missing_masks = {
        target: masks for target, masks in missing_masks_by_target.items() if masks
    }

    if non_empty_missing_masks:
        ds_missing_masks = _merge_dataarrays_by_target(
            dataarrays_by_target=non_empty_missing_masks
        )

        for target in non_empty_missing_masks:
            mask_name = f"{target}_missing_mask"

            if mask_name in ds.variables:
                raise ValueError(
                    f"Cannot create missing-data mask '{mask_name}' "
                    "because that variable already exists in the output."
                )

            ds[mask_name] = ds_missing_masks[target].astype(bool)
            missing_mask_variable_names.add(mask_name)

    # need to drop the encoding so that we can write to zarr with new chunksizes
    ds = ds.drop_encoding()

    # default to making a single chunk for each dimension if chunksize is not specified
    # in the config
    logger.info(f"Chunking dataset with {chunking_config}")
    chunks = {dim: chunking_config.get(dim, int(ds[dim].count())) for dim in ds.dims}

    ds = chunk_dataset(ds, chunks)

    splitting = config.output.splitting

    if splitting is not None:
        splits = splitting.splits

        logger.info(
            f"Setting splitting information to define `{list(splits.keys())}` splits "
            f"along dimension `{splitting.dim}`"
        )

        for split_name, split_config in splits.items():
            if split_config.compute_statistics is not None:
                ds_split = ds.sel(
                    {splitting.dim: slice(split_config.start, split_config.end)}
                )

                logger.info(f"Computing statistics for split {split_name}")

                ds_split_for_statistics = ds_split.drop_vars(
                    list(missing_mask_variable_names),
                    errors="ignore",
                )

                # Exclude values that were originally missing from statistics,
                # even when the missing-data strategy filled them.
                for mask_name in missing_mask_variable_names:
                    target = mask_name.removesuffix("_missing_mask")

                    if (
                        mask_name in ds_split
                        and target in ds_split_for_statistics
                    ):
                        ds_split_for_statistics[target] = (
                            ds_split_for_statistics[target].where(
                                ~ds_split[mask_name].astype(bool)
                            )
                        )

                split_stats = calc_stats(
                    ds=ds_split_for_statistics,
                    statistics_config=split_config.compute_statistics,
                    splitting_dim=splitting.dim,
                )

                split_stats = calc_stats(
                    ds=ds_split_for_statistics,
                    statistics_config=split_config.compute_statistics,
                    splitting_dim=splitting.dim,
                )

                for op, op_dataarrays in split_stats.items():
                    for var_name, da in op_dataarrays.items():
                        ds[f"{var_name}__{split_name}__{op}"] = da

        # add a new variable which contains the start, stop for each split, the coords would then be the split names
        # and the data would be the start, stop values
        split_vals = np.array([[split.start, split.end] for split in splits.values()])

        da_splits = xr.DataArray(
            split_vals,
            dims=["split_name", "split_part"],
            coords={"split_name": list(splits.keys()), "split_part": ["start", "end"]},
        )

        ds["splits"] = da_splits

    # ensure any dimensions for which coordinate values aren't yet set that
    # these are given integer values. This will for example apply when stacking
    # (x, y)-coordinates to a grid-index coordinate. These need unique values
    # for later reference.
    for d in ds.dims:
        if d not in ds.coords:
            ds[d] = np.arange(ds[d].size)

    if config.output.domain_cropping is not None:
        domain_cropping = config.output.domain_cropping

        assert config_interior_domain is not None

        ds_interior_domain = create_dataset(
            config=config_interior_domain,
            config_dir=interior_config_dir,
        )

        logger.info(
            f"Cropping dataset using convex hull "
            f"({'including' if domain_cropping.include_interior_points else 'excluding'} interior points "
            f"and including margin of {domain_cropping.margin_width_degrees} degrees) "
            f"of {config.output.domain_cropping.interior_dataset_config_path} dataset "
        )

        ds = crop_with_convex_hull(
            ds=ds,
            ds_reference=ds_interior_domain,
            margin_thickness=domain_cropping.margin_width_degrees,
            include_interior_points=domain_cropping.include_interior_points,
        )
        ds = crop_with_convex_hull(
            ds=ds,
            ds_reference=ds_interior_domain,
            margin_thickness=domain_cropping.margin_width_degrees,
            include_interior_points=domain_cropping.include_interior_points,
        )

        for mask_name in missing_mask_variable_names:
            if mask_name in ds:
                ds[mask_name] = ds[mask_name].fillna(False).astype(bool)

    ds.attrs = {}
    ds.attrs["schema_version"] = config.schema_version
    ds.attrs["dataset_version"] = config.dataset_version
    ds.attrs["created_on"] = datetime.datetime.now().replace(microsecond=0).isoformat()
    ds.attrs[
        "created_with"
    ] = "mllam-data-prep (https://github.com/mllam/mllam-data-prep)"
    ds.attrs["mdp_version"] = f"v{__version__}"
    ds.attrs["creation_config"] = config.to_yaml()

    return ds


def create_dataset_zarr(
    fp_config: Path,
    fp_zarr: Optional[Union[str, Path]] = None,
    overwrite: str = "always",
):
    """
    Create a dataset from the input datasets specified in the config file and
    write it to a zarr dataset. The path to the zarr dataset is the same as the
    config file (unless `fp_zarr` is provided), but with the extension changed
    to '.zarr'.

    Parameters
    ----------
    fp_config : Path
        The path to the configuration file.
    fp_zarr : Path, optional
        The path to the zarr file to write the dataset to. If not provided, the zarr file will be written
        to the same directory as the config file with the extension changed to '.zarr'.
    overwrite : str, optional
        How to handle an existing dataset at the provided path. Options are:
        - "always": Always delete the existing dataset (default)
        - "never": Never delete the existing dataset
        - "on_config_change": Only delete the existing dataset if the configuration has changed
    """
    config = Config.from_yaml_file(file=fp_config)

    if fp_zarr is None:
        fp_zarr = fp_config.parent / fp_config.name.replace(".yaml", ".zarr")
    else:
        fp_zarr = Path(fp_zarr)

    if fp_zarr.exists():
        if overwrite == "never":
            ds_existing = xr.open_zarr(fp_zarr)
            try:
                config_differences = find_config_differences(
                    config=config, ds_existing=ds_existing
                )
            except UnsupportedMllamDataPrepVersion:
                config_differences = None

            ex_str = (
                f"There already exists a dataset at {fp_zarr}, and the overwrite option is set to 'never'. "
                "Either delete the existing dataset or set overwrite='always' to overwrite it. "
            )
            # try and parse the differences in the config in case the existing
            # dataset was created with a supported version
            if config_differences:
                ex_str += (
                    "The existing dataset was created with a different configuration than the current one. "
                    "Differences between existing and new configuration: \n"
                    f"{yaml.dump(config_differences, default_flow_style=False)}"
                )
            raise FileExistsError(ex_str)
        elif overwrite == "on_config_change":
            try:
                ds_existing = xr.open_zarr(fp_zarr)
                config_differences = find_config_differences(
                    config=config, ds_existing=ds_existing
                )
            except UnsupportedMllamDataPrepVersion as ex:
                raise FileExistsError(
                    f"There already exists a dataset at {fp_zarr}, however it was created with an older version of mllam-data-prep "
                    "and so doesn't contain a record of the configuration used to create it. Either delete the existing dataset or "
                    "set overwrite='always' to overwrite it."
                ) from ex

            if config_differences:
                logger.info(
                    "The existing dataset was created with a different configuration than the current one."
                )
                diff_yaml = yaml.dump(config_differences, default_flow_style=False)
                logger.info(
                    f"Differences between existing and new configuration:\n{diff_yaml}"
                )
                logger.info(f"Removing existing dataset at {fp_zarr}")
                shutil.rmtree(fp_zarr)
            else:
                logger.info(
                    f"Skipping creation of writing of dataset to {fp_zarr} as the configuration is unchanged"
                )
                return
        elif overwrite == "always":
            logger.info(f"Removing existing dataset at {fp_zarr}")
            shutil.rmtree(fp_zarr)
        else:
            raise NotImplementedError(
                f"Unsupported overwrite option {overwrite}. Options are 'always', 'never', or 'on_config_change'"
            )

    ds = create_dataset(
        config=config,
        config_dir=Path(fp_config).resolve().parent,
    )

    logger.info("Writing dataset to zarr")

    # use zstd compression since it has a good balance of speed and compression ratio
    # https://engineering.fb.com/2016/08/31/core-infra/smaller-and-faster-data-compression-with-zstandard/
    if Version(zarr.__version__) >= Version("3"):
        compressor = BloscCodec(cname="zstd", clevel=3, shuffle=BloscShuffle.bitshuffle)
        encoding = {v: {"compressors": compressor} for v in ds.data_vars}
    else:
        compressor = Blosc(cname="zstd", clevel=1, shuffle=Blosc.BITSHUFFLE)
        encoding = {v: {"compressor": compressor} for v in ds.data_vars}

    # default mode to "w-" so that an error is raised if the dataset already exists
    ds.to_zarr(fp_zarr, consolidated=True, mode="w-", encoding=encoding)
    logger.info(f"Wrote training-ready dataset to {fp_zarr}")

    logger.info(ds)
