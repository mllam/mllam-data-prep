"""Unit tests for the `mllam_data_prep.ops.derive_variable.time_components` module."""

import datetime
from typing import Union

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from mllam_data_prep.ops.derive_variable.time_components import (
    calculate_day_of_year,
    calculate_hour_of_day,
)


@pytest.mark.parametrize("time", [1, 10, 1000], indirect=True)
@pytest.mark.parametrize(
    "component",
    [
        "cos",
        "sin",
    ],
)
def test_hour_of_day(
    time: Union[np.datetime64, datetime.datetime, xr.DataArray], component: str
):
    """Test the `calculate_hour_of_day` function.

    Function from mllam_data_prep.ops.derive_variable.time_components.
    """
    if isinstance(time, (xr.DataArray, datetime.datetime)):
        calculate_hour_of_day(time, component=component)
    else:
        with pytest.raises(TypeError):
            calculate_hour_of_day(time, component=component)


@pytest.mark.parametrize("component", ["cos", "sin"])
def test_hour_of_day_sub_hourly(component: str):
    """Sub-hourly time steps are encoded with the fractional hour of day."""
    time = xr.DataArray(
        pd.date_range("2026-06-01T00:00", "2026-06-01T23:59:30", freq="30s"),
        dims="time",
    )
    hours = time.dt.hour + time.dt.minute / 60 + time.dt.second / 3600
    fn = np.sin if component == "sin" else np.cos
    expected = fn(2 * np.pi * hours / 24)

    encoded = calculate_hour_of_day(time, component=component)
    np.testing.assert_allclose(encoded.values, expected.values)
    # every time step of the day gets its own encoding
    assert len(np.unique(np.round(encoded.values, 12))) > len(time) // 2

    for t in (time[61], time[1500]):
        dt = pd.Timestamp(t.values).to_pydatetime()
        np.testing.assert_allclose(
            calculate_hour_of_day(dt, component=component), encoded.sel(time=t)
        )


def test_hour_of_day_hourly_unchanged():
    """Times on the full hour give the encoding of the integer hour."""
    time = xr.DataArray(
        pd.date_range("2026-06-01T00:00", periods=24, freq="h"), dims="time"
    )
    np.testing.assert_allclose(
        calculate_hour_of_day(time, component="sin").values,
        np.sin(2 * np.pi * np.arange(24) / 24),
        atol=1e-12,
    )


@pytest.mark.parametrize("time", [1, 10, 1000], indirect=True)
@pytest.mark.parametrize(
    "component",
    [
        "cos",
        "sin",
    ],
)
def test_day_of_year(
    time: Union[np.datetime64, datetime.datetime, xr.DataArray], component: str
):
    """Test the `calculate_day_of_year` function.

    Function from mllam_data_prep.ops.derive_variable.time_components.
    """

    if isinstance(time, (xr.DataArray, datetime.datetime)):
        calculate_day_of_year(time, component=component)
    else:
        with pytest.raises(TypeError):
            calculate_day_of_year(time, component=component)
