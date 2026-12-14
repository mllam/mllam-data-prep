import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import dataclass_wizard
import xarray as xr
from dataclass_wizard import JSONWizard
from deepdiff import DeepDiff
from packaging.version import Version


class InvalidConfigException(Exception):
    pass


def validate_config(config_inputs):
    """
    Validate that, in the config:
    - either `variables` or `derived_variables` are present in the config
    - if both `variables` and `derived_variables` are present, that they don't
      add the same variables to the dataset

    Parameters
    ----------
    config_inputs: Dict[str, InputDataset]

    Returns
    -------
    """
    for input_dataset_name, input_dataset in config_inputs.items():
        if not input_dataset.variables and not input_dataset.derived_variables:
            raise InvalidConfigException(
                f"Input dataset '{input_dataset_name}' is missing the keys `variables` and/or"
                " `derived_variables`. Make sure that you update the config so that the input"
                f" dataset '{input_dataset_name}' contains at least either a `variables` or"
                " `derived_variables` section."
            )
        elif input_dataset.variables and input_dataset.derived_variables:
            # Check so that there are no overlapping variables
            if isinstance(input_dataset.variables, list):
                variable_vars = input_dataset.variables
            elif isinstance(input_dataset.variables, dict):
                variable_vars = input_dataset.variables.keys()
            else:
                raise TypeError(
                    f"Expected an instance of list or dict, but got {type(input_dataset.variables)}."
                )

            derived_variable_vars = input_dataset.derived_variables.keys()
            common_vars = list(set(variable_vars) & set(derived_variable_vars))

            if len(common_vars) > 0:
                raise InvalidConfigException(
                    "Both `variables` and `derived_variables` include the following variables name(s):"
                    f" '{', '.join(common_vars)}'. This is not allowed. Make sure that there"
                    " are no overlapping variable names between `variables` and `derived_variables`,"
                    f" either by renaming or removing '{', '.join(common_vars)}' from one of them."
                )

        # Validate missing-data configuration.
        missing_data = input_dataset.missing_data
        if missing_data is None:
            continue

        # Validate the maximum allowed missing-value fraction.
        if missing_data.max_nan_fraction is not None:
            fraction = missing_data.max_nan_fraction

            if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
                raise InvalidConfigException(
                    f"Input dataset '{input_dataset_name}': "
                    "`max_nan_fraction` must be a number between 0.0 and 1.0."
                )

            try:
                is_valid_fraction = math.isfinite(fraction) and 0.0 <= fraction <= 1.0
            except OverflowError:
                is_valid_fraction = False

            if not is_valid_fraction:
                raise InvalidConfigException(
                    f"Input dataset '{input_dataset_name}': "
                    "`max_nan_fraction` must be between 0.0 and 1.0."
                )

        # Validate threshold scope.
        valid_scopes = {"global", "per_variable", "per_sample"}

        if (
            not isinstance(missing_data.threshold_scope, str)
            or missing_data.threshold_scope not in valid_scopes
        ):
            raise InvalidConfigException(
                f"Input dataset '{input_dataset_name}': "
                f"Invalid threshold_scope '{missing_data.threshold_scope}'. "
                f"Expected one of {sorted(valid_scopes)}."
            )

        # Validate missing-data strategy.
        valid_strategies = {"error", "fill_value", "interpolate", "drop"}

        if (
            not isinstance(missing_data.strategy, str)
            or missing_data.strategy not in valid_strategies
        ):
            raise InvalidConfigException(
                f"Input dataset '{input_dataset_name}': "
                f"Invalid strategy '{missing_data.strategy}'. "
                f"Expected one of {sorted(valid_strategies)}."
            )

        # Validate mask configuration.
        if not isinstance(missing_data.create_mask, bool):
            raise InvalidConfigException(
                f"Input dataset '{input_dataset_name}': "
                "`create_mask` must be a boolean."
            )

        # Validate fill-value strategy.
        if missing_data.strategy == "fill_value":
            fill_value = missing_data.fill_value

            if fill_value is None:
                raise InvalidConfigException(
                    f"Input dataset '{input_dataset_name}': "
                    "`fill_value` must be provided when strategy is 'fill_value'."
                )

            if isinstance(fill_value, bool) or not isinstance(fill_value, (int, float)):
                raise InvalidConfigException(
                    f"Input dataset '{input_dataset_name}': "
                    "`fill_value` must be a finite number."
                )

            try:
                is_finite = math.isfinite(fill_value)
            except OverflowError:
                is_finite = False

            if not is_finite:
                raise InvalidConfigException(
                    f"Input dataset '{input_dataset_name}': "
                    "`fill_value` must be a finite number."
                )

        # Validate sample dimension for drop strategy.
        if missing_data.strategy == "drop" and (
            not isinstance(missing_data.sample_dim, str)
            or not missing_data.sample_dim.strip()
        ):
            raise InvalidConfigException(
                f"Input dataset '{input_dataset_name}': "
                "`sample_dim` must be a non-empty dimension name "
                "when strategy is 'drop'."
            )

        # Validate sample dimension for per-sample threshold scope.
        if missing_data.threshold_scope == "per_sample" and (
            not isinstance(missing_data.sample_dim, str)
            or not missing_data.sample_dim.strip()
        ):
            raise InvalidConfigException(
                f"Input dataset '{input_dataset_name}': "
                "`sample_dim` must be a non-empty dimension name "
                "for the 'per_sample' threshold scope."
            )

        # Validate interpolation dimension.
        if missing_data.strategy == "interpolate" and (
            not isinstance(missing_data.interpolation_dim, str)
            or not missing_data.interpolation_dim.strip()
        ):
            raise InvalidConfigException(
                f"Input dataset '{input_dataset_name}': "
                "`interpolation_dim` must be a non-empty dimension name "
                "when strategy is 'interpolate'."
            )


@dataclass
class Range:
    """
    Defines a range for a variable to be used for selection, i.e.
    `xarray.Dataset.sel({var_name}: slice({start}, {end}, {step}))`, the variable
    name is the key in the dictionary and the slice object is created from the
    `start`, `end`, and `step` attributes.

    Attributes
    ----------
    start: str
        The start of the range, e.g. "1990-09-03T00:00", 0, or 0.0.
    end: str
        The end of the range, e.g. "1990-09-04T00:00", 1, or 1.0.
    step: str
        The step size for the range, e.g. "PT3H", 1, or 1.0. If not given
        then the entire range will be selected.
    """

    start: Union[str, int, float]
    end: Union[str, int, float]
    step: Optional[Union[str, int, float]] = None


@dataclass
class ValueSelection:
    """
    Defines a selection on the coordinate values of a variable, the
    `values` attribute can either be a list of values to select or a
    `Range` object to select a range of values. This is used to create
    a slice object for the selection. Optionally, the `units` attribute can be
    used to specify the units of the values which will used to ensure that
    the `units` attribute of the variable has the same value.

    Attributes:
        values: The values to select.
        units: The units of the values.
    """

    values: Union[List[Union[float, int]], Range]
    units: Optional[str] = None


@dataclass
class DerivedVariable:
    """
    Defines a derived variables, where the function (for calculating the variable) and
    the kwargs (arguments to function) are specified. kwargs can contain both arguments
    which should extract/select data from the input dataset, in which case they should
    have the "ds_input." prefix to distinguish them from other argument that should not
    be extracted from the dataset (e.g. a string to indicate if the sine or cosine
    component should be extracted).

    Optionally, attributes to the derived variable can be specified in `attrs`, e.g.
    {"attrs": "units": "W*m**-2, "long_name": "top-of-the-atmosphere radiation"}.
    In case a function does not return an `xr.DataArray` with the required attributes
    (`units` and `long_name`) set, these have to be specified in `attrs`.

    Attributes:
        kwargs: Variables required for calculating the derived variable.
        function: Function used to calculate the derived variable.
        attrs: Attributes (e.g. `units` and `long_name`) to set for the derived variable.
    """

    kwargs: Dict[str, str]
    function: str
    attrs: Optional[Dict[str, str]] = field(default_factory=dict)


@dataclass
class DimMapping:
    """
    Defines the process for mapping dimensions and variables from an input
    dataset to a single new dimension (as in dimension in the
    output dataset of the dataset generation).

    There are three methods implemented for mapping:
    - "rename":
        Renames a dimension in the dataset to a new name.

        E.g. adding a dim-mapping as `{"time": {"method": "rename", "dim": "analysis_time"}}`
        will rename the "analysis_time" dimension in the input dataset to "time" dimension in the output.

    - "stack_variables_by_var_name":
        Stacks all variables along a new dimension that is mapped to the output dimensions name given.

        E.g. adding a dim-mapping as
        `{"state_feature": {"method": "stack_variables_by_var_name", "name_format": "{var_name}{altitude}m", dims: [altitude]}}`
        will stack all variables in the input dataset along the "state_feature" dimension in the output
        and the coordinate values will be given as f"{var_name}{altitude}m" where `var_name` is the name
        of the variable and `altitude` is the value of the "altitude" coordinate.
        If any dimensions are specified in the `dims` attribute, then the these dimensions will
        also be stacked into this new dimension, and the `name_format` attribute can be used to
        use the coordinate values from the stacked dimensions in the new coordinate values.

    - "stack":
        Stacks the provided coordinates and maps the result to the output dimension.

        E.g. `{"grid_index": {"method": "stack", "dims": ["x", "y"]}}` will stack the "x" and "y"
        dimensions in the input dataset into a new "grid_index" dimension in the output.

    Attributes:
        method: The method used for mapping.
        dims: The dimensions to be mapped.
        name_format: The format for naming the mapped dimensions.

    Attributes
    ----------
    method: str
        The method used for mapping. The options are:
        - "rename": Renames a dimension in the dataset to a new name.
        - "stack_variables_by_var_name": Stacks all variables along a new dimension that is mapped to the output dimensions name given.
        - "stack": Stacks the provided coordinates and maps the result to the output dimension.
    dims: List[str]
        The dimensions to be mapped when using the "stack" or "stack_variables_by_var_name" methods.
    dim: str
        The dimension to be renamed when using the "rename" method.
    name_format: str
        The format for naming the mapped dimensions when using the "stack_variables_by_var_name" method.
    """

    method: str
    dims: Optional[List[str]] = None
    dim: Optional[str] = None
    name_format: Optional[str] = field(default=None)
    coord_ranges: Optional[Dict[str, Range]] = field(default_factory=dict)


@dataclass
class MissingData:
    max_nan_fraction: Optional[float] = None
    threshold_scope: str = "per_variable"
    strategy: str = "error"
    fill_value: Optional[float] = None
    sample_dim: Optional[str] = None
    interpolation_dim: Optional[str] = None
    create_mask: bool = False


@dataclass
class InputDataset:
    """
    Definition of a single input dataset which will be mapped to one the
    variables that have been defined as output variables in the produced dataset
    (i.e. the input variables for model architecture being targeted by the dataset).
    The definition for a input dataset includes setting
        1) the path to the dataset,
        2) the expected dimensions of the dataset,
        3) the variables to select from the dataset (and optionally subsection
           along the coordinates for each variable) or the variables to derive
           from the dataset, and finally
        4) the method by which the dimensions and variables of the dataset are
           mapped to one of the output variables (this includes stacking of all
           the selected variables into a new single variable along a new coordinate,
           and may include renaming and stacking dimensions existing dimensions).

    Attributes
    ----------
    path: str
        Path to the dataset, e.g. the path to a zarr dataset or netCDF file.
        This can be anything that can be passed to `xarray.open_dataset`
    dims: List[str]
        List of the expected dimensions of the dataset. E.g. `["time", "x", "y"]`.
        These will be checked to ensure consistency of the dataset being read.
    dim_mapping: Dict[str, DimMapping]
        Mapping of the variables and dimensions in the input dataset to the dimensions of the
        output variable (`target_output_variable`). The key is the name of the output dimension to map to
        and the ´DimMapping´ describes how to map the dimensions and variables of the input dataset
        to this input dimension for the output variable.
    target_output_variable: str
        The name of the output variable (i.e. the name of a variable that that is expected by
        the architecture to exist in the training dataset). If multiple datasets map to the same variable,
        then the data from all datasets will be concatenated along the dimension that isn't shared
        (e.g. two datasets that coincide in space and time will only differ in the feature dimension,
        so the two will be combined by concatenating along the feature dimension).
        If a single shared coordinate cannot be found then an exception will be raised.
    variables: Union[List[str], Dict[str, Dict[str, ValueSelection]]]
        List of the variables to select from the dataset. E.g. `["temperature", "precipitation"]`
        or a dictionary where the keys are the variable names and the values are dictionaries
        defining the selection for each variable. E.g. `{"temperature": levels: {"values": [1000, 950, 900]}}`
        would select the "temperature" variable and only the levels 1000, 950, and 900.
    derived_variables: Dict[str, DerivedVariable]
        Dictionary of variables to derive from the dataset, where the keys are the names variables will be given and
        the values are `DerivedVariable` definitions that specify how to derive a variable.
    """

    path: str
    dims: List[str]
    dim_mapping: Dict[str, DimMapping]
    target_output_variable: str
    variables: Optional[Union[List[str], Dict[str, Dict[str, ValueSelection]]]] = None
    derived_variables: Optional[Dict[str, DerivedVariable]] = None
    attributes: Optional[Dict[str, Any]] = field(default_factory=dict)
    coord_ranges: Optional[Dict[str, Range]] = None
    missing_data: Optional[MissingData] = None


@dataclass
class Statistics:
    """
    Define the statistics to compute for the output dataset, this includes defining
    the the statistics to compute and the dimensions to compute the statistics over.
    The statistics will be computed for each variable in the output dataset seperately.

    Attributes
    ----------
    ops: List[str]
        The statistics to compute, e.g. ["mean", "std", "min", "max"].
    dims: List[str]
        The dimensions to compute the statistics over, e.g. ["time", "grid_index"].
    """

    ops: List[str]
    dims: List[str]


@dataclass
class Split:
    """
    Define the `start` and `end` coordinate value (e.g. time) for a split of the dataset and optionally
    the statistics to compute for the split.

    Attributes
    ----------
    start: str
        The start of the split, e.g. "1990-09-03T00:00".
    end: str
        The end of the split, e.g. "1990-09-04T00:00".
    compute_statistics: StatisticsInput
        The statistics to compute for the split.
    """

    start: str
    end: str
    compute_statistics: Optional[Statistics] = None


@dataclass
class Splitting:
    """
    dim: str
        The dimension to split the dataset along, e.g. "time", this must be provided if splits are defined.

    splits: Dict[str, Split]
        Defines the splits of the dataset, the keys are the names of the splits and the values
        are the `Split` objects defining the start and end of the split. Optionally, the
        `compute_statistics` attribute can be used to define the statistics to compute for the split.
    """

    dim: str
    splits: Dict[str, Split]


@dataclass
class ConvexHullCropping:
    """
    Define the method applied for cropping the spatial domain before writing
    the transformed output dataset. This is typically used when you want to
    create a dataset to provide data in a boundary around a limited-area
    domain.

    The cropping is done by creating a convex hull around the spatial
    coordinates of an *interior* dataset (this will typically be the
    "limited-area" domain when doing Limited Area Modelling) and then including
    all points that are within a margin of the convex hull boundary. In addition
    to including the points inside the defined margin around the convex hull,
    you can also include the points inside the convex hull of the interior
    dataset by setting the `include_interior` attribute to `True`.

    Attributes
    ----------
    margin_width_degrees: float
        The width (in degrees) of the margin applied to the convex hull
        boundary of the interior dataset used to define the cropping domain.
    interior_dataset_config_path: str
        The path to the configuration file for the dataset defining the interior domain
    include_interior_points: bool
        Whether to include the points inside the convex hull of the interior dataset
    """

    margin_width_degrees: float
    interior_dataset_config_path: str
    include_interior_points: bool = False


@dataclass
class Output:
    """
    Definition of the output dataset that will be created by the dataset generation, you should
    adapt this to the architecture of the model that you are going to using the dataset with. This
    includes defining what input variables the architecture expects (and the dimensions of each),
    the expected value range for each coordinate, and the chunking information for each dimension.

    Attributes
    ----------
    variables: Dict[str, List[str]]
        Defines the variables of the produced output, i.e. the input variables for the model
        architecture. The keys are the variable names to create and the values are lists of
        the dimensions. E.g. `{"static": ["grid_index", "feature"], "state": ["time",
        "grid_index", "state_feature"]}` would define that the architecture expects a variable
        named "static" with dimensions "grid_index" and "feature" and a variable named "state" with
        dimensions "time", "grid_index", and "state_feature".

    coord_ranges: Dict[str, Range]
        Defines the expected value range for each coordinate. The keys are the
        name of the coordinate and the values are the range, e.g.
        `{"time": {"start": "1990-09-03T00:00", "end": "1990-09-04T00:00", "step": "PT3H"}}`
        would define that the "time" coordinate should have values between
        "1990-09-03T00:00" and "1990-09-04T00:00" with a step size of 3 hours.
        These range definitions are both used to ensure that the input dataset
        has the expected range and to select the correct values from the input
        dataset. If not given then the entire range will be selected.

    chunking: Dict[str, int]
        Defines the chunking information for each dimension. The keys are the
        names of the dimensions and the values are the chunk size for that dimension.
        If chunking is not specified for a dimension, then the entire dimension
        will be a single chunk.

    splitting: Splitting
        Defines the splits of the dataset (e.g. train, test, validation), the dimension to split
        the dataset along, and optionally the statistics to compute for each split.

    domain_cropping: ConvexHullCropping
        Defines the method applied for cropping the spatial domain before writing
        the transformed output dataset. This is typically used when you want to
        create a dataset to provide data in a boundary around a limited-area
        domain.
    """

    variables: Dict[str, List[str]]
    coord_ranges: Dict[str, Range] = field(default_factory=dict)
    chunking: Dict[str, int] = field(default_factory=dict)
    splitting: Optional[Splitting] = None
    domain_cropping: Optional[ConvexHullCropping] = None


@dataclass
class Config(dataclass_wizard.JSONWizard, dataclass_wizard.YAMLWizard):
    """Configuration for the model.

    Attributes:
        schema_version: Version of the config file schema.
        dataset_version: Version of the dataset itself.
        architecture: Information about the model architecture this dataset is intended for.
        inputs: Input datasets for the model.

    Attributes
    ----------
    output: Output
        Information about the structure of the output from mllam-data-prep, you should set this
        to matchthe model architecture this dataset is intended for. This
        covers defining what input variables the architecture expects (and the dimensions of each),
        the expected value range for each coordinate, and the chunking information for each dimension.
    inputs: Dict[str, InputDataset]
        Input datasets for the model. The keys are the names of the datasets and the values are
        the input dataset configurations.
    extra: Dict[str, Any]
        Extra information to include in the config file. This will be ignored by the
        `mllam_data_prep` library, but can be used to include additional information
        that is useful for the user.
    schema_version: str
        Version string for the config file schema.
    dataset_version: str
        Version string for the dataset itself.
    """

    output: Output
    inputs: Dict[str, InputDataset]
    schema_version: str
    dataset_version: str
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        validate_config(self.inputs)

    class _(JSONWizard.Meta):
        raise_on_unknown_json_key = True


class UnsupportedMllamDataPrepVersion(Exception):
    pass


def find_config_differences(
    config: Config, ds_existing: xr.Dataset
) -> Union[None, dict]:
    """
    Compare the provided config against the one the provided dataset is created
    from (which is stored in the `creation_config` attribute), and return the
    differences.

    Parameters
    ----------
    config : Config
        The configuration object to compare against
    ds_existing : xr.Dataset
        The existing dataset to compare against

    Returns
    -------
    Union[None, dict]
        If the configurations are the same, returns None. If they are different, returns
        a dictionary of the differences.

    Raises
    ------
    UnsupportedMllamDataPrepVersion
        If the existing dataset was created with an older version of mllam-data-prep
        that does not have the `creation_config` attribute

    """
    required_mdp_version = Version("v0.6.0")

    config_mdp_version = Version(ds_existing.attrs["mdp_version"])
    if config_mdp_version < required_mdp_version:
        raise UnsupportedMllamDataPrepVersion(
            "The existing dataset was created with an older version of mllam-data-prep "
            f"({config_mdp_version}), and does not have the creation_config attribute "
            f"(added in v{required_mdp_version}). Please delete the existing dataset "
            "or set overwrite='always' to overwrite it."
        )
    else:
        existing_config_yaml = ds_existing.attrs.get("creation_config", None)
        if existing_config_yaml is None:
            raise ValueError(
                "The provided dataset does not have a creation_config attribute"
            )
        existing_config = Config.from_yaml(existing_config_yaml)
        if existing_config != config:
            differences = DeepDiff(
                existing_config.to_dict(), config.to_dict(), ignore_order=True
            ).to_dict()
            return differences

        return None


if __name__ == "__main__":
    import argparse

    argparser = argparse.ArgumentParser()
    argparser.add_argument(
        "-f", help="Path to the yaml file to load.", default="example.danra.yaml"
    )
    args = argparser.parse_args()

    assert args.f.endswith(".yaml"), "Config file must have a .yaml extension."
    config = Config.from_yaml_file(args.f)
    import rich

    rich.print(config)
