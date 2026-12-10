"""Tests for ADF / PP / KPSS stationarity output completeness."""

import numpy as np
import pandas as pd
from geofinbert.econometrics.stationarity import run_single_unit_root_tests


def test_adf_result_completeness():
    rng = np.random.default_rng(42)
    stationary = pd.Series(rng.normal(size=80))
    res = run_single_unit_root_tests(stationary, variable="oil_ret_pct", country="Global", transformation="Log Return")
    for req_col in ("Variable", "Country", "Transformation", "ADF statistic", "p-value", "Critical values", "Lag", "Observations", "Decision"):
        assert req_col in res
    assert res["p-value"] < 0.05
    assert "Stationary" in res["Decision"]
