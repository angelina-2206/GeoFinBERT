"""Tests for evaluation metrics, MAPE on positive levels, VaR exceedance, regression tables, and DM/CW."""

import numpy as np
import pandas as pd
from geofinbert.forecasting.evaluation import (
    evaluate_return_forecast,
    evaluate_volatility_forecast,
    evaluate_price_level_forecast,
    evaluate_var_violations,
    diebold_mariano_test,
    clark_west_test,
)
from geofinbert.econometrics.regression import fit_hac_ols


def test_metrics_and_coefficient_table_generation():
    rng = np.random.default_rng(42)
    y = rng.normal(size=50)
    p1 = y + rng.normal(scale=0.1, size=50)
    p2 = y + rng.normal(scale=0.6, size=50)

    assert evaluate_return_forecast(y, p1)["rmse"] < evaluate_return_forecast(y, p2)["rmse"]
    assert evaluate_price_level_forecast(np.abs(y) + 10.0, np.abs(p1) + 10.0)["mape_pct"] >= 0.0
    assert evaluate_volatility_forecast(np.abs(y) + 0.1, np.abs(p1) + 0.1)["qlike"] >= 0.0
    var_r = evaluate_var_violations(y, np.abs(p1) + 0.5)
    assert 0.0 <= var_r["var_violation_rate"] <= 1.0

    dm = diebold_mariano_test(y, p1, p2)
    assert dm["dm_stat"] < 0
    cw = clark_west_test(y, p2, p1)
    assert cw["cw_stat"] > 0

    df = pd.DataFrame({"y": y, "x1": p1, "x2": rng.normal(size=50)})
    tab = fit_hac_ols(df, "y", ["x1", "x2"], "test_spec", country="Brazil")
    assert set(["coef", "std_err", "t_stat", "p_value", "ci_95_low", "ci_95_high", "significance", "n_obs", "r_squared"]).issubset(tab.columns)
