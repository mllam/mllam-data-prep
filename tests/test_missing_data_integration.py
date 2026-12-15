import tempfile
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import mllam_data_prep as mdp
import tests.data as testdata
from mllam_data_prep.create_dataset import create_dataset_zarr


def _set_missing_data_schema_version(config):
    """Use the schema version that introduced missing-data configuration."""
    config.schema_version = "v0.8.0"
    return config


def create_config_with_missing_value():
    """Create a test config and introduce one missing input value."""
    tmpdir = tempfile.TemporaryDirectory()

    config = testdata.create_input_datasets_and_config(
        identifier="missing_data",
        tmpdir=tmpdir,
        data_categories=["state"],
        nx=2,
        ny=2,
    )
    config = _set_missing_data_schema_version(config)
    input_config = next(iter(config.inputs.values()))

    with xr.open_zarr(input_config.path) as input_ds:
        ds_input = input_ds.load()

    ds_input["pres_seasurface"].values[0, 0, 0] = np.nan
    ds_input.to_zarr(input_config.path, mode="w")

    return tmpdir, config, input_config


def test_fill_value_and_missing_mask_in_dataset_pipeline():
    """Test filling missing values and preserving their original positions."""
    tmpdir, config, input_config = create_config_with_missing_value()

    try:
        input_config.missing_data = mdp.config.MissingData(
            strategy="fill_value",
            fill_value=-999.0,
            create_mask=True,
        )

        config.output.splitting = mdp.config.Splitting(
            dim="time",
            splits={
                "train": mdp.config.Split(
                    start="1990-09-03T00:00",
                    end="1990-09-09T00:00",
                    compute_statistics=mdp.config.Statistics(
                        ops=["mean", "std"],
                        dims=["time", "grid_index"],
                    ),
                ),
            },
        )

        ds_output = mdp.create_dataset(config=config)

        assert (
            ds_output["state"]
            .isel(time=0, grid_index=0, state_feature=0)
            .compute()
            .item()
            == -999.0
        )

        assert "state_missing_mask" in ds_output
        assert ds_output["state_missing_mask"].dtype == bool

        assert (
            ds_output["state_missing_mask"]
            .isel(time=0, grid_index=0, state_feature=0)
            .compute()
            .item()
        )

        # The mask must not become an additional model feature.
        assert ds_output.sizes["state_feature"] == 1

        assert not bool(ds_output["state"].isnull().any().compute().item())

        # Statistics should be computed for the model variable.
        assert "state__train__mean" in ds_output
        assert "state__train__std" in ds_output

        # Auxiliary masks must not generate model statistics.
        assert "state_missing_mask__train__mean" not in ds_output
        assert "state_missing_mask__train__std" not in ds_output

    finally:
        tmpdir.cleanup()


def test_drop_strategy_in_dataset_pipeline():
    """Test that incomplete time samples are removed from the output."""
    tmpdir, config, input_config = create_config_with_missing_value()

    try:
        input_config.missing_data = mdp.config.MissingData(
            strategy="drop",
            sample_dim="analysis_time",
        )

        ds_output = mdp.create_dataset(config=config)

        # The input contains five time samples. The first is incomplete.
        assert ds_output.sizes["time"] == 4

        assert not bool(ds_output["state"].isnull().any().compute().item())

    finally:
        tmpdir.cleanup()


def test_interpolate_strategy_in_dataset_pipeline():
    """Test interpolation of an interior missing value along analysis_time."""
    tmpdir, config, input_config = create_config_with_missing_value()

    try:
        with xr.open_zarr(input_config.path) as input_ds:
            ds_input = input_ds.load()

        # Remove the boundary NaN introduced by the shared helper.
        ds_input["pres_seasurface"].values[0, 0, 0] = 0.0

        # Introduce only an interior missing value.
        ds_input["pres_seasurface"].values[2, 0, 0] = np.nan

        ds_input.to_zarr(input_config.path, mode="w")

        input_config.missing_data = mdp.config.MissingData(
            strategy="interpolate",
            interpolation_dim="analysis_time",
        )

        ds_output = mdp.create_dataset(config=config)

        assert ds_output.sizes["time"] == 5

        assert not bool(ds_output["state"].isnull().any().compute().item())

        # Linear interpolation should equal the average of adjacent values.
        expected = (
            ds_input["pres_seasurface"].values[1, 0, 0]
            + ds_input["pres_seasurface"].values[3, 0, 0]
        ) / 2

        actual = (
            ds_output["state"]
            .isel(time=2, grid_index=0, state_feature=0)
            .compute()
            .item()
        )

        assert actual == pytest.approx(expected)

    finally:
        tmpdir.cleanup()


def test_error_strategy_in_dataset_pipeline():
    """Test that the pipeline rejects input containing missing values."""
    tmpdir, config, input_config = create_config_with_missing_value()

    try:
        input_config.missing_data = mdp.config.MissingData(
            strategy="error",
        )

        with pytest.raises(ValueError, match="(?i)missing"):
            mdp.create_dataset(config=config)

    finally:
        tmpdir.cleanup()


def test_missing_mask_survives_zarr_round_trip():
    """Test that missing-data masks are correctly written to and read from Zarr."""
    tmpdir, config, input_config = create_config_with_missing_value()

    try:
        input_config.missing_data = mdp.config.MissingData(
            strategy="fill_value",
            fill_value=-999.0,
            create_mask=True,
        )

        config_path = Path(tmpdir.name) / "config.yaml"
        output_path = Path(tmpdir.name) / "output.zarr"

        config.to_yaml_file(config_path)

        create_dataset_zarr(
            fp_config=config_path,
            fp_zarr=output_path,
        )

        with xr.open_zarr(output_path) as ds:
            ds_output = ds.load()

        assert "state_missing_mask" in ds_output
        assert ds_output["state_missing_mask"].dtype == bool

        assert (
            ds_output["state_missing_mask"]
            .isel(time=0, grid_index=0, state_feature=0)
            .item()
        )

        assert (
            ds_output["state"].isel(time=0, grid_index=0, state_feature=0).item()
            == -999.0
        )

    finally:
        tmpdir.cleanup()


def test_missing_mask_covers_all_inputs_sharing_target():
    """Test that a target mask includes every input contributing to that target."""
    tmpdir = tempfile.TemporaryDirectory()

    try:
        # Create the state input independently.
        state_config = testdata.create_input_datasets_and_config(
            identifier="shared_target_state",
            tmpdir=tmpdir,
            data_categories=["state"],
            nx=2,
            ny=2,
        )

        # Create the forcing input independently to avoid fixture key collisions.
        forcing_config = testdata.create_input_datasets_and_config(
            identifier="shared_target_forcing",
            tmpdir=tmpdir,
            data_categories=["forcing"],
            nx=2,
            ny=2,
        )

        state_input = next(iter(state_config.inputs.values()))
        forcing_input = next(iter(forcing_config.inputs.values()))

        # Introduce a missing value in the state input.
        with xr.open_zarr(state_input.path) as input_ds:
            ds_input = input_ds.load()

        ds_input["pres_seasurface"].values[0, 0, 0] = np.nan
        ds_input.to_zarr(state_input.path, mode="w")

        # Both inputs contribute to the same output target.
        forcing_input.target_output_variable = "state"

        # Both inputs must map their features to the same output dimension.
        forcing_input.dim_mapping["state_feature"] = forcing_input.dim_mapping.pop(
            "forcing_feature"
        )

        # Only the state input explicitly requests a missing-data mask.
        state_input.missing_data = mdp.config.MissingData(
            strategy="fill_value",
            fill_value=-999.0,
            create_mask=True,
        )

        # Combine both inputs into one configuration.
        state_config.inputs.update(forcing_config.inputs)
        state_config = _set_missing_data_schema_version(state_config)

        ds_output = mdp.create_dataset(config=state_config)

        assert "state" in ds_output
        assert "state_missing_mask" in ds_output

        # Both inputs should contribute features to the shared target.
        assert ds_output.sizes["state_feature"] == 2

        # The mask should have the same dimensions and shape as the output.
        assert ds_output["state_missing_mask"].dims == ds_output["state"].dims
        assert ds_output["state_missing_mask"].shape == ds_output["state"].shape

        # Exactly one original value is missing across both input features.
        assert int(ds_output["state_missing_mask"].sum().compute().item()) == 1

        # The missing position must be recorded at the expected sample and grid point.
        assert bool(
            ds_output["state_missing_mask"]
            .isel(time=0, grid_index=0)
            .any()
            .compute()
            .item()
        )

    finally:
        tmpdir.cleanup()


def test_drop_strategy_keeps_shared_target_inputs_aligned():
    """Test that dropping samples preserves alignment across shared inputs."""
    tmpdir = tempfile.TemporaryDirectory()

    try:
        state_config = testdata.create_input_datasets_and_config(
            identifier="shared_drop_state",
            tmpdir=tmpdir,
            data_categories=["state"],
            nx=2,
            ny=2,
        )

        forcing_config = testdata.create_input_datasets_and_config(
            identifier="shared_drop_forcing",
            tmpdir=tmpdir,
            data_categories=["forcing"],
            nx=2,
            ny=2,
        )

        state_input = next(iter(state_config.inputs.values()))
        forcing_input = next(iter(forcing_config.inputs.values()))

        # Introduce a missing value in the first state sample.
        with xr.open_zarr(state_input.path) as input_ds:
            ds_input = input_ds.load()

        expected_times = ds_input["analysis_time"].values[1:].copy()
        ds_input["pres_seasurface"].values[0, 0, 0] = np.nan
        ds_input.to_zarr(state_input.path, mode="w")

        # Make both inputs contribute to the same output target.
        forcing_input.target_output_variable = "state"
        forcing_input.dim_mapping["state_feature"] = forcing_input.dim_mapping.pop(
            "forcing_feature"
        )

        # Drop the affected sample from the state input.
        state_input.missing_data = mdp.config.MissingData(
            strategy="drop",
            sample_dim="analysis_time",
        )

        state_config.inputs.update(forcing_config.inputs)
        state_config = _set_missing_data_schema_version(state_config)

        ds_output = mdp.create_dataset(config=state_config)

        np.testing.assert_array_equal(
            ds_output["time"].values,
            expected_times,
        )

        assert "state" in ds_output
        assert ds_output.sizes["state_feature"] == 2

        # Both inputs must have the same remaining samples.
        assert not bool(ds_output["state"].isnull().any().compute().item())

    finally:
        tmpdir.cleanup()


def test_drop_strategy_preserves_static_inputs_sharing_target():
    """Test that static inputs are preserved when shared target samples are dropped."""
    tmpdir = tempfile.TemporaryDirectory()

    try:
        state_config = testdata.create_input_datasets_and_config(
            identifier="static_drop_state",
            tmpdir=tmpdir,
            data_categories=["state"],
            nx=2,
            ny=2,
        )

        static_config = testdata.create_input_datasets_and_config(
            identifier="static_drop_static",
            tmpdir=tmpdir,
            data_categories=["static"],
            nx=2,
            ny=2,
        )

        state_input = next(iter(state_config.inputs.values()))
        static_input = next(iter(static_config.inputs.values()))

        # Record the expected samples and introduce a missing state value.
        with xr.open_zarr(state_input.path) as input_ds:
            ds_input = input_ds.load()

        expected_times = ds_input["analysis_time"].values[1:].copy()
        ds_input["pres_seasurface"].values[0, 0, 0] = np.nan
        ds_input.to_zarr(state_input.path, mode="w")

        # Make the static input contribute features to the state target.
        static_input.target_output_variable = "state"
        static_input.dim_mapping["state_feature"] = static_input.dim_mapping.pop(
            "static_feature"
        )

        # Drop the affected sample from the time-dependent state input.
        state_input.missing_data = mdp.config.MissingData(
            strategy="drop",
            sample_dim="analysis_time",
        )

        state_config.inputs.update(static_config.inputs)
        state_config = _set_missing_data_schema_version(state_config)

        ds_output = mdp.create_dataset(config=state_config)

        np.testing.assert_array_equal(
            ds_output["time"].values,
            expected_times,
        )

        # Both dynamic and static features should be present.
        expected_feature_count = len(state_input.variables) + len(
            static_input.variables
        )
        assert ds_output.sizes["state_feature"] == expected_feature_count

        # Static features should be broadcast across the retained time samples.
        assert ds_output["state"].sizes["time"] == len(expected_times)
        assert not bool(ds_output["state"].isnull().any().compute().item())

    finally:
        tmpdir.cleanup()


def test_drop_strategy_rejects_missing_shared_target_sample_coordinates():
    """Test that shared inputs with incompatible sample coordinates fail clearly."""
    tmpdir = tempfile.TemporaryDirectory()

    try:
        state_config = testdata.create_input_datasets_and_config(
            identifier="shared_mismatch_state",
            tmpdir=tmpdir,
            data_categories=["state"],
            nx=2,
            ny=2,
        )

        forcing_config = testdata.create_input_datasets_and_config(
            identifier="shared_mismatch_forcing",
            tmpdir=tmpdir,
            data_categories=["forcing"],
            nx=2,
            ny=2,
        )

        state_input = next(iter(state_config.inputs.values()))
        forcing_input = next(iter(forcing_config.inputs.values()))

        # Make both inputs contribute to the same output target.
        forcing_input.target_output_variable = "state"
        forcing_input.dim_mapping["state_feature"] = forcing_input.dim_mapping.pop(
            "forcing_feature"
        )

        # Change a timestamp that the state input will need after dropping
        # its first incomplete sample.
        with xr.open_zarr(forcing_input.path) as input_ds:
            ds_input = input_ds.load()

        sample_times = ds_input["analysis_time"].values.copy()
        sample_times[1] += np.timedelta64(1, "h")
        ds_input = ds_input.assign_coords(analysis_time=sample_times)
        ds_input.to_zarr(forcing_input.path, mode="w")

        # Make the first state sample incomplete so it gets dropped.
        with xr.open_zarr(state_input.path) as input_ds:
            ds_input = input_ds.load()

        ds_input["pres_seasurface"].values[0, 0, 0] = np.nan
        ds_input.to_zarr(state_input.path, mode="w")

        state_input.missing_data = mdp.config.MissingData(
            strategy="drop",
            sample_dim="analysis_time",
        )

        state_config.inputs.update(forcing_config.inputs)
        state_config = _set_missing_data_schema_version(state_config)

        with pytest.raises(
            mdp.InvalidConfigException,
            match="missing sample coordinates required to align",
        ):
            mdp.create_dataset(config=state_config)

    finally:
        tmpdir.cleanup()
