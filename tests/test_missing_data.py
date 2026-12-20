import numpy as np
import pytest
import xarray as xr

from mllam_data_prep.ops.missing_data import (
    apply_missing_data_strategy,
    calculate_missing_fraction,
    validate_missing_data_threshold,
)


@pytest.fixture
def sample_dataset():
    return xr.Dataset(
        {
            "temperature": (
                ("time", "x"),
                [
                    [1.0, np.nan],
                    [3.0, 4.0],
                ],
            ),
            "pressure": (
                ("time", "x"),
                [
                    [np.nan, 10.0],
                    [20.0, 30.0],
                ],
            ),
        },
        coords={
            "time": [0, 1],
            "x": [0, 1],
        },
    )


def test_per_variable_missing_fraction(sample_dataset):
    result = calculate_missing_fraction(
        sample_dataset,
        scope="per_variable",
    )

    assert result["temperature"] == pytest.approx(0.25)
    assert result["pressure"] == pytest.approx(0.25)


def test_global_missing_fraction(sample_dataset):
    result = calculate_missing_fraction(
        sample_dataset,
        scope="global",
    )

    assert result["global"] == pytest.approx(0.25)


def test_per_sample_missing_fraction(sample_dataset):
    result = calculate_missing_fraction(
        sample_dataset,
        scope="per_sample",
        sample_dim="time",
    )

    assert result["0"] == pytest.approx(0.5)
    assert result["1"] == pytest.approx(0.0)


def test_per_sample_requires_sample_dim(sample_dataset):
    with pytest.raises(ValueError, match="sample_dim"):
        calculate_missing_fraction(
            sample_dataset,
            scope="per_sample",
        )


def test_per_sample_rejects_static_variables(sample_dataset):
    dataset = sample_dataset.copy()
    dataset["elevation"] = ("x", [100.0, 200.0])

    with pytest.raises(ValueError, match="elevation"):
        calculate_missing_fraction(
            dataset,
            scope="per_sample",
            sample_dim="time",
        )


def test_invalid_scope_raises(sample_dataset):
    with pytest.raises(ValueError, match="Invalid missing-data scope"):
        calculate_missing_fraction(
            sample_dataset,
            scope="invalid",
        )


def test_empty_dataset_raises():
    with pytest.raises(ValueError, match="empty dataset"):
        calculate_missing_fraction(xr.Dataset())


def test_empty_variable_raises():
    dataset = xr.Dataset({"temperature": (("time",), np.array([], dtype=float))})

    with pytest.raises(ValueError, match="empty variable"):
        calculate_missing_fraction(dataset, scope="per_variable")


def test_threshold_accepts_fraction_below_limit():
    validate_missing_data_threshold(
        {"temperature": 0.10},
        max_nan_fraction=0.20,
    )


def test_threshold_accepts_fraction_equal_to_limit():
    validate_missing_data_threshold(
        {"temperature": 0.20},
        max_nan_fraction=0.20,
    )


def test_threshold_rejects_fraction_above_limit():
    with pytest.raises(ValueError, match="threshold exceeded"):
        validate_missing_data_threshold(
            {"temperature": 0.25},
            max_nan_fraction=0.20,
        )


def test_threshold_checks_every_variable():
    with pytest.raises(ValueError, match="pressure"):
        validate_missing_data_threshold(
            {
                "temperature": 0.10,
                "pressure": 0.30,
            },
            max_nan_fraction=0.20,
        )


def test_threshold_none_disables_validation():
    validate_missing_data_threshold(
        {"temperature": 1.0},
        max_nan_fraction=None,
    )


def test_error_strategy_rejects_missing_values(sample_dataset):
    with pytest.raises(ValueError, match="Missing values found"):
        apply_missing_data_strategy(sample_dataset, strategy="error")


def test_fill_value_strategy(sample_dataset):
    result, mask = apply_missing_data_strategy(
        sample_dataset,
        strategy="fill_value",
        fill_value=0.0,
        create_mask=True,
    )

    assert not bool(result.isnull().any().compute().to_array().any().item())
    assert result["temperature"].values[0, 1] == 0.0
    assert result["pressure"].values[0, 0] == 0.0
    assert bool(mask["temperature"].values[0, 1])
    assert not bool(mask["temperature"].values[0, 0])


def test_fill_value_requires_value(sample_dataset):
    with pytest.raises(ValueError, match="fill_value"):
        apply_missing_data_strategy(
            sample_dataset,
            strategy="fill_value",
        )


def test_interpolation_strategy():
    dataset = xr.Dataset(
        {
            "temperature": (
                ("time",),
                [1.0, np.nan, 3.0],
            )
        },
        coords={"time": [0, 1, 2]},
    )

    result, mask = apply_missing_data_strategy(
        dataset,
        strategy="interpolate",
        interpolation_dim="time",
        create_mask=True,
    )

    np.testing.assert_allclose(
        result["temperature"].values,
        [1.0, 2.0, 3.0],
    )
    assert bool(mask["temperature"].values[1])


def test_interpolation_rejects_unresolved_boundary_nan():
    dataset = xr.Dataset(
        {
            "temperature": (
                ("time",),
                [np.nan, 2.0, 3.0],
            )
        },
        coords={"time": [0, 1, 2]},
    )

    with pytest.raises(ValueError, match="could not resolve"):
        apply_missing_data_strategy(
            dataset,
            strategy="interpolate",
            interpolation_dim="time",
        )


def test_interpolation_requires_dimension(sample_dataset):
    with pytest.raises(ValueError, match="does not exist"):
        apply_missing_data_strategy(
            sample_dataset,
            strategy="interpolate",
            interpolation_dim="height",
        )


def test_drop_strategy_rejects_empty_result(sample_dataset):
    ds = sample_dataset.copy()
    ds["pressure"] = ds["pressure"].where(ds["time"] == 0)

    with pytest.raises(ValueError, match="leave the dataset empty"):
        apply_missing_data_strategy(
            ds,
            strategy="drop",
            sample_dim="time",
        )


def test_drop_strategy_keeps_complete_samples():
    dataset = xr.Dataset(
        {
            "temperature": (
                ("time", "x"),
                [
                    [1.0, 2.0],
                    [np.nan, 4.0],
                    [5.0, 6.0],
                ],
            ),
            "pressure": (
                ("time", "x"),
                [
                    [10.0, 20.0],
                    [30.0, 40.0],
                    [50.0, 60.0],
                ],
            ),
        },
        coords={"time": [0, 1, 2], "x": [0, 1]},
    )

    result, mask = apply_missing_data_strategy(
        dataset,
        strategy="drop",
        sample_dim="time",
        create_mask=True,
    )

    np.testing.assert_array_equal(result.time.values, [0, 2])
    assert result.sizes["time"] == 2
    assert mask.sizes["time"] == 2
    assert not bool(result.isnull().any().compute().to_array().any().item())


def test_invalid_strategy_raises(sample_dataset):
    with pytest.raises(ValueError, match="Invalid missing-data strategy"):
        apply_missing_data_strategy(
            sample_dataset,
            strategy="invalid",
        )


def test_per_sample_missing_fraction_without_explicit_coordinate():
    dataset = xr.Dataset(
        {
            "temperature": (
                ("sample",),
                [1.0, np.nan, 3.0],
            )
        }
    )

    result = calculate_missing_fraction(
        dataset,
        scope="per_sample",
        sample_dim="sample",
    )

    assert result == {
        "0": 0.0,
        "1": 1.0,
        "2": 0.0,
    }


def test_per_sample_rejects_duplicate_string_labels():
    dataset = xr.Dataset(
        {
            "temperature": (
                ("sample",),
                [1.0, np.nan],
            )
        },
        coords={
            "sample": np.array([1, "1"], dtype=object),
        },
    )

    with pytest.raises(ValueError, match="not unique"):
        calculate_missing_fraction(
            dataset,
            scope="per_sample",
            sample_dim="sample",
        )


def test_drop_strategy_preserves_static_variables():
    dataset = xr.Dataset(
        {
            "temperature": (
                ("time", "x"),
                [
                    [1.0, 2.0],
                    [np.nan, 4.0],
                    [5.0, 6.0],
                ],
            ),
            "elevation": (
                ("x",),
                [100.0, 200.0],
            ),
        },
        coords={
            "time": [0, 1, 2],
            "x": [0, 1],
        },
    )

    result, mask = apply_missing_data_strategy(
        dataset,
        strategy="drop",
        sample_dim="time",
        create_mask=True,
    )

    np.testing.assert_array_equal(result.time.values, [0, 2])
    np.testing.assert_array_equal(
        result["elevation"].values,
        [100.0, 200.0],
    )

    assert result["elevation"].dims == ("x",)
    assert mask["elevation"].dims == ("x",)


def test_drop_strategy_rejects_missing_static_variables():
    dataset = xr.Dataset(
        {
            "temperature": (
                ("time", "x"),
                [
                    [1.0, 2.0],
                    [np.nan, 4.0],
                ],
            ),
            "elevation": (
                ("x",),
                [100.0, np.nan],
            ),
        },
        coords={
            "time": [0, 1],
            "x": [0, 1],
        },
    )

    with pytest.raises(ValueError, match="static variables"):
        apply_missing_data_strategy(
            dataset,
            strategy="drop",
            sample_dim="time",
        )


def test_drop_strategy_handles_variable_with_only_sample_dimension():
    dataset = xr.Dataset(
        {
            "temperature": (
                ("sample",),
                [1.0, np.nan, 3.0],
            )
        },
        coords={"sample": [0, 1, 2]},
    )

    result, mask = apply_missing_data_strategy(
        dataset,
        strategy="drop",
        sample_dim="sample",
        create_mask=True,
    )

    np.testing.assert_array_equal(result.sample.values, [0, 2])
    np.testing.assert_array_equal(
        result["temperature"].values,
        [1.0, 3.0],
    )
    assert mask.sizes["sample"] == 2
