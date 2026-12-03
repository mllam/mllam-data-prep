import pytest
from dataclass_wizard.errors import MissingFields, UnknownJSONKey

import mllam_data_prep as mdp
from mllam_data_prep.config import (
    InputDataset,
    InvalidConfigException,
    MissingData,
    validate_config,
)

INVALID_EXTRA_FIELDS_CONFIG_YAML = """
schema_version: v0.1.0
dataset_version: v0.1.0

output:
  variables:
    static: [grid_index, feature]
  coord_ranges:
    time:
      start: 1990-09-03T00:00
      end: 1990-09-04T00:00
      step: PT3H

inputs: {}
foobar: 42
"""

MISSING_FIELDS_CONFIG_YAML = """
schema_version: v0.1.0
dataset_version: v0.1.0
"""


def test_get_config_issues():
    """Test that the Config class raises the correct exceptions when the YAML file is invalid."""
    with pytest.raises(UnknownJSONKey):
        mdp.Config.from_yaml(INVALID_EXTRA_FIELDS_CONFIG_YAML)

    with pytest.raises(MissingFields):
        mdp.Config.from_yaml(MISSING_FIELDS_CONFIG_YAML)


VALID_EXAMPLE_CONFIG_YAML = """
schema_version: v0.1.0
dataset_version: v0.1.0

output:
  variables:
    static: [grid_index, feature]
    state: [time, grid_index, state_feature]
    forcing: [time, grid_index, forcing_feature]
  coord_ranges:
    time:
      start: 1990-09-03T00:00
      end: 1990-09-04T00:00
      step: PT3H
  splitting:
    dim: time
    splits:
      train:
        start: 1990-09-03T00:00
        end: 1990-09-06T00:00
        compute_statistics:
          ops: [mean, std]
          dims: [grid_index, time]
      validation:
        start: 1990-09-06T00:00
        end: 1990-09-07T00:00
      test:
        start: 1990-09-07T00:00
        end: 1990-09-09T00:00

inputs:
  danra_height_levels:
    path: ~/Desktop/mldev/height_levels.zarr
    dims: [time, x, y, altitude]
    variables:
      u:
        altitude:
          values: [100, ]
          units: m
      v:
        altitude:
          values: [100, ]
          units: m
    dim_mapping:
      time:
        method: rename
        dim: time
      state_feature:
        method: stack_variables_by_var_name
        dims: [altitude]
        name_format: f"{var_name}{altitude}m"
      grid_index:
        method: flatten
        dims: [x, y]
    target_output_variable: state

  danra_surface:
    path: ~/Desktop/mldev/single_levels.zarr
    dims: [time, x, y]
    variables:
      - pres_seasurface
    dim_mapping:
      time:
        method: rename
        dim: time
      grid_index:
        method: flatten
        dims: [x, y]
      forcing_feature:
        method: stack_variables_by_var_name
        name_format: f"{var_name}"
    target_output_variable: forcing
"""


def test_get_config_nested():
    config = mdp.Config.from_yaml(VALID_EXAMPLE_CONFIG_YAML)

    for dataset_name, input_config in config.inputs.items():
        assert input_config.path is not None
        assert input_config.variables is not None
        assert input_config.target_output_variable is not None
        with pytest.raises(AttributeError):
            input_config.foobarfield


def test_config_roundtrip():
    original_config = mdp.Config.from_yaml(VALID_EXAMPLE_CONFIG_YAML)
    roundtrip_config_dict = mdp.Config.from_dict(original_config.to_dict())
    roundtrip_config_yaml = mdp.Config.from_yaml(original_config.to_yaml())
    roundtrip_config_json = mdp.Config.from_json(original_config.to_json())
    assert original_config == roundtrip_config_dict
    assert original_config == roundtrip_config_yaml
    assert original_config == roundtrip_config_json


def make_input_dataset(missing_data=None):
    return InputDataset(
        path="dummy.zarr",
        dims=["time", "x", "y"],
        dim_mapping={},
        target_output_variable="state",
        variables=["temperature"],
        missing_data=missing_data,
    )


@pytest.mark.parametrize(
    "fraction",
    [-0.1, 1.1, float("nan"), float("inf"), -float("inf"), True, "0.5"],
)
def test_invalid_max_nan_fraction(fraction):
    dataset = make_input_dataset(MissingData(max_nan_fraction=fraction))

    with pytest.raises(InvalidConfigException):
        validate_config({"input": dataset})


@pytest.mark.parametrize(
    "scope",
    ["invalid", "variable", "sample", "dataset", ""],
)
def test_invalid_missing_data_threshold_scope(scope):
    dataset = make_input_dataset(MissingData(threshold_scope=scope))

    with pytest.raises(InvalidConfigException):
        validate_config({"input": dataset})


@pytest.mark.parametrize("scope", [[], {}, None])
def test_invalid_missing_data_threshold_scope_type(scope):
    dataset = make_input_dataset(MissingData(threshold_scope=scope))

    with pytest.raises(InvalidConfigException):
        validate_config({"input": dataset})


@pytest.mark.parametrize(
    "scope",
    ["global", "per_variable", "per_sample"],
)
def test_valid_missing_data_threshold_scope(scope):
    dataset = make_input_dataset(
        MissingData(
            threshold_scope=scope,
            sample_dim="time" if scope == "per_sample" else None,
        )
    )

    validate_config({"input": dataset})


@pytest.mark.parametrize(
    "strategy",
    ["invalid", "mean", "dropna", ""],
)
def test_invalid_missing_data_strategy(strategy):
    dataset = make_input_dataset(MissingData(strategy=strategy))

    with pytest.raises(InvalidConfigException):
        validate_config({"input": dataset})


@pytest.mark.parametrize("strategy", [[], {}, None])
def test_invalid_missing_data_strategy_type(strategy):
    dataset = make_input_dataset(MissingData(strategy=strategy))

    with pytest.raises(InvalidConfigException):
        validate_config({"input": dataset})


def test_fill_value_strategy_requires_fill_value():
    dataset = make_input_dataset(MissingData(strategy="fill_value"))

    with pytest.raises(InvalidConfigException):
        validate_config({"input": dataset})


def test_drop_strategy_requires_sample_dim():
    dataset = make_input_dataset(MissingData(strategy="drop"))

    with pytest.raises(InvalidConfigException):
        validate_config({"input": dataset})


def test_per_sample_scope_requires_sample_dim():
    dataset = make_input_dataset(MissingData(threshold_scope="per_sample"))

    with pytest.raises(InvalidConfigException):
        validate_config({"input": dataset})


def test_interpolate_strategy_requires_interpolation_dim():
    dataset = make_input_dataset(MissingData(strategy="interpolate"))

    with pytest.raises(InvalidConfigException):
        validate_config({"input": dataset})


def test_valid_fill_value_configuration():
    dataset = make_input_dataset(
        MissingData(
            strategy="fill_value",
            fill_value=0.0,
        )
    )

    validate_config({"input": dataset})


def test_valid_drop_configuration():
    dataset = make_input_dataset(
        MissingData(
            strategy="drop",
            sample_dim="time",
        )
    )

    validate_config({"input": dataset})


def test_valid_interpolation_configuration():
    dataset = make_input_dataset(
        MissingData(
            strategy="interpolate",
            interpolation_dim="time",
        )
    )

    validate_config({"input": dataset})


@pytest.mark.parametrize(
    "create_mask",
    [0, 1, "true", "false", None],
)
def test_invalid_create_mask(create_mask):
    dataset = make_input_dataset(MissingData(create_mask=create_mask))

    with pytest.raises(InvalidConfigException):
        validate_config({"input": dataset})


def test_valid_create_mask_configuration():
    dataset = make_input_dataset(
        MissingData(
            strategy="fill_value",
            fill_value=-999.0,
            create_mask=True,
        )
    )

    validate_config({"input": dataset})


@pytest.mark.parametrize(
    "fill_value",
    [True, float("nan"), float("inf"), -float("inf"), "0"],
)
def test_invalid_fill_value(fill_value):
    dataset = make_input_dataset(
        MissingData(
            strategy="fill_value",
            fill_value=fill_value,
        )
    )

    with pytest.raises(InvalidConfigException):
        validate_config({"input": dataset})


def test_invalid_extremely_large_integer_fill_value():
    dataset = make_input_dataset(
        MissingData(
            strategy="fill_value",
            fill_value=10**1000,
        )
    )

    with pytest.raises(
        InvalidConfigException,
        match="finite number",
    ):
        validate_config({"input": dataset})


@pytest.mark.parametrize("fraction", [0.0, 1.0])
def test_valid_max_nan_fraction_boundaries(fraction):
    dataset = make_input_dataset(MissingData(max_nan_fraction=fraction))

    validate_config({"input": dataset})


@pytest.mark.parametrize(
    "sample_dim",
    ["", " "],
)
def test_invalid_sample_dim(sample_dim):
    dataset = make_input_dataset(
        MissingData(
            strategy="drop",
            sample_dim=sample_dim,
        )
    )

    with pytest.raises(InvalidConfigException):
        validate_config({"input": dataset})


@pytest.mark.parametrize(
    "interpolation_dim",
    ["", " "],
)
def test_invalid_interpolation_dim(interpolation_dim):
    dataset = make_input_dataset(
        MissingData(
            strategy="interpolate",
            interpolation_dim=interpolation_dim,
        )
    )

    with pytest.raises(InvalidConfigException):
        validate_config({"input": dataset})
