"""Tests for date alignment, percentage log returns, and VIX monthly averaging."""

import numpy as np
import pandas as pd
from geofinbert.data.alignment import aggregate_daily_to_monthly_mean, enforce_forecast_origin_lag
from geofinbert.data.preprocessing import compute_pct_log_return, compute_yoy_inflation_from_cpi


def test_date_alignment_and_vix_monthly_average():
    daily = pd.DataFrame({
        "date": ["2024-01-02", "2024-01-03", "2024-02-01"],
        "vix": [10.0, 20.0, 30.0],
    })
    m = aggregate_daily_to_monthly_mean(daily, value_cols=["vix"])
    assert len(m) == 2
    assert np.isclose(m.loc[0, "vix"], 15.0)


def test_pct_return_and_yoy_inflation():
    p = pd.Series([100.0, 100.0 * np.exp(0.05)])
    r = compute_pct_log_return(p)
    assert np.isclose(r.iloc[1], 5.0)
    cpi = pd.Series([100.0] * 12 + [104.0])
    inf = compute_yoy_inflation_from_cpi(cpi)
    assert np.isclose(inf.iloc[12], 4.0)


def test_forecast_origin_lag():
    df = pd.DataFrame({"date": [1, 2, 3], "gpr": [10.0, 20.0, 30.0]})
    lagged = enforce_forecast_origin_lag(df, ["gpr"], lag=1)
    assert pd.isna(lagged.loc[0, "gpr"])
    assert lagged.loc[1, "gpr"] == 10.0
