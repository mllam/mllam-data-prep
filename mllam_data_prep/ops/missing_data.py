from typing import Dict, Optional

import xarray as xr


def _validate_sample_dim(ds: xr.Dataset, sample_dim: str) -> None:
    """Validate that the sample dimension exists in all data variables."""
    if sample_dim not in ds.dims:
        raise ValueError(
            f"Sample dimension '{sample_dim}' does not exist in the dataset."
        )

    invalid_variables = [
        name
        for name, variable in ds.data_vars.items()
        if sample_dim not in variable.dims
    ]

    if invalid_variables:
        raise ValueError(
            f"All variables must contain sample dimension '{sample_dim}' "
            "when using per-sample threshold scope. "
            f"Variables without it: {invalid_variables}."
        )


def calculate_missing_fraction(
    ds: xr.Dataset,
    scope: str = "per_variable",
    sample_dim: Optional[str] = None,
) -> Dict[str, float]:
    """
    Calculate missing-value fractions using the requested scope.

    Returns
    -------
    Dict[str, float]
        Missing fractions keyed by variable name, or by sample label
        for per-sample scope.
    """
    valid_scopes = {"global", "per_variable", "per_sample"}

    if scope not in valid_scopes:
        raise ValueError(
            f"Invalid missing-data scope '{scope}'. "
            f"Expected one of {sorted(valid_scopes)}."
        )

    if not ds.data_vars:
        raise ValueError(
            "Cannot calculate missing-value fractions for an empty dataset."
        )

    for name, variable in ds.data_vars.items():
        if variable.size == 0:
            raise ValueError(
                f"Cannot calculate missing-value fraction for empty "
                f"variable '{name}'."
            )

    if scope == "per_variable":
        variable_fractions: Dict[str, float] = {}

        for name, variable in ds.data_vars.items():
            missing_count = variable.isnull().sum()
            total_count = variable.size

            variable_fractions[name] = float(
                (missing_count / total_count).compute().item()
            )

        return variable_fractions

    if scope == "global":
        total_missing = sum(
            variable.isnull().sum() for variable in ds.data_vars.values()
        )

        total_values = sum(variable.size for variable in ds.data_vars.values())

        fraction = (total_missing / total_values).compute().item()

        return {"global": float(fraction)}

    if not sample_dim:
        raise ValueError(
            "'sample_dim' must be provided for per-sample threshold scope."
        )

    _validate_sample_dim(ds, sample_dim)

    missing_by_sample: Optional[xr.DataArray] = None
    total_by_sample: Optional[xr.DataArray] = None

    for variable in ds.data_vars.values():
        reduction_dims = [dim for dim in variable.dims if dim != sample_dim]

        variable_missing = variable.isnull().sum(dim=reduction_dims)
        variable_total = variable.notnull().sum(
            dim=reduction_dims
        ) + variable.isnull().sum(dim=reduction_dims)

        if missing_by_sample is None:
            missing_by_sample = variable_missing
            total_by_sample = variable_total
        else:
            missing_by_sample = missing_by_sample + variable_missing
            total_by_sample = total_by_sample + variable_total

    # The dataset was checked to contain at least one variable.
    assert missing_by_sample is not None
    assert total_by_sample is not None

    if bool((total_by_sample == 0).any().compute().item()):
        raise ValueError(
            "Cannot calculate missing-value fraction for samples "
            "containing no values."
        )

    sample_fractions = missing_by_sample / total_by_sample
    values = sample_fractions.compute().values

    # get_index() also works when the dimension has no explicit coordinate.
    sample_labels = sample_fractions.get_index(sample_dim).tolist()
    string_labels = [str(sample) for sample in sample_labels]

    if len(set(string_labels)) != len(string_labels):
        raise ValueError(
            f"Sample coordinates along '{sample_dim}' are not unique "
            "after conversion to strings. Cannot identify samples "
            "unambiguously."
        )

    return {label: float(value) for label, value in zip(string_labels, values)}


def validate_missing_data_threshold(
    fractions: Dict[str, float],
    max_nan_fraction: Optional[float] = None,
) -> None:
    """Validate calculated missing fractions against the configured limit."""
    if max_nan_fraction is None:
        return

    exceeded = {
        name: fraction
        for name, fraction in fractions.items()
        if fraction > max_nan_fraction
    }

    if exceeded:
        raise ValueError(
            "Missing-data threshold exceeded. "
            f"Maximum allowed fraction: {max_nan_fraction}. "
            f"Observed fractions: {exceeded}."
        )


def apply_missing_data_strategy(
    ds: xr.Dataset,
    strategy: str = "error",
    fill_value: Optional[float] = None,
    sample_dim: Optional[str] = None,
    interpolation_dim: Optional[str] = None,
    create_mask: bool = False,
) -> tuple[xr.Dataset, Optional[xr.Dataset]]:
    """
    Apply a missing-data handling strategy to a dataset.

    Returns
    -------
    tuple
        Processed dataset and an optional dataset containing the
        original missing-value mask.
    """
    valid_strategies = {"error", "fill_value", "interpolate", "drop"}

    if strategy not in valid_strategies:
        raise ValueError(
            f"Invalid missing-data strategy '{strategy}'. "
            f"Expected one of {sorted(valid_strategies)}."
        )

    if not ds.data_vars:
        raise ValueError("Cannot apply missing-data handling to an empty dataset.")

    if strategy == "fill_value" and fill_value is None:
        raise ValueError("'fill_value' must be provided when strategy is 'fill_value'.")

    if strategy == "interpolate":
        if not interpolation_dim:
            raise ValueError("'interpolation_dim' must be provided for interpolation.")

        if interpolation_dim not in ds.dims:
            raise ValueError(
                f"Interpolation dimension '{interpolation_dim}' "
                "does not exist in the dataset."
            )

    sample_variables = []

    if strategy == "drop":
        if not sample_dim:
            raise ValueError("'sample_dim' must be provided for strategy 'drop'.")

        if sample_dim not in ds.dims:
            raise ValueError(
                f"Sample dimension '{sample_dim}' does not exist in the dataset."
            )

        sample_variables = [
            (name, variable)
            for name, variable in ds.data_vars.items()
            if sample_dim in variable.dims
        ]

        if not sample_variables:
            raise ValueError(
                f"No data variables contain sample dimension '{sample_dim}'."
            )

        # Static variables cannot be repaired by dropping samples.
        static_missing = [
            name
            for name, variable in ds.data_vars.items()
            if sample_dim not in variable.dims
            and bool(variable.isnull().any().compute().item())
        ]

        if static_missing:
            raise ValueError(
                "Cannot use the 'drop' strategy because static variables "
                "contain missing values and do not depend on the sample "
                f"dimension: {static_missing}."
            )

    # Preserve original missing positions before processing.
    mask = (
        xr.Dataset({name: variable.isnull() for name, variable in ds.data_vars.items()})
        if create_mask
        else None
    )

    has_missing = any(
        bool(variable.isnull().any().compute().item())
        for variable in ds.data_vars.values()
    )

    if not has_missing:
        return ds.copy(), mask

    if strategy == "error":
        raise ValueError(
            "Missing values found in the input dataset and strategy is 'error'."
        )

    if strategy == "fill_value":
        return ds.fillna(fill_value), mask

    if strategy == "interpolate":
        processed = ds.copy()

        for name, variable in ds.data_vars.items():
            if interpolation_dim in variable.dims:
                try:
                    processed[name] = variable.chunk(
                        {interpolation_dim: -1}
                    ).interpolate_na(
                        dim=interpolation_dim,
                        method="linear",
                    )
                except (ValueError, TypeError) as ex:
                    raise ValueError(
                        f"Could not interpolate variable '{name}' along dimension "
                        f"'{interpolation_dim}': {ex}"
                    ) from ex

        remaining_missing = [
            name
            for name, variable in processed.data_vars.items()
            if bool(variable.isnull().any().compute().item())
        ]

        if remaining_missing:
            raise ValueError(
                "Interpolation could not resolve all missing values. "
                "Remaining missing values found in: "
                f"{remaining_missing}. Check boundary NaNs and interpolation "
                "coordinates."
            )

        return processed, mask

    # Drop samples containing missing values in any sample-dependent variable.
    missing_by_sample: Optional[xr.DataArray] = None

    for _, variable in sample_variables:
        reduction_dims = [dim for dim in variable.dims if dim != sample_dim]

        if reduction_dims:
            variable_missing = variable.isnull().any(dim=reduction_dims)
        else:
            variable_missing = variable.isnull()

        if missing_by_sample is None:
            missing_by_sample = variable_missing
        else:
            missing_by_sample = missing_by_sample | variable_missing

    assert missing_by_sample is not None

    keep_samples = (~missing_by_sample).compute()

    if not bool(keep_samples.any().item()):
        raise ValueError("Dropping missing samples would leave the dataset empty.")

    processed = ds.isel({sample_dim: keep_samples})

    if mask is not None:
        mask = mask.isel({sample_dim: keep_samples})

    return processed, mask
