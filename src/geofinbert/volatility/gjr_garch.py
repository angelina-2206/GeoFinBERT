"""GJR-GARCH(1,1) Asymmetric Leverage Volatility Model (Draft.pdf Table 3 & Hypothesis H6)."""

from typing import Any, Dict, List
import warnings
import numpy as np
import pandas as pd
from arch import arch_model
from geofinbert.volatility.garch import _extract_arch_param_table


def forecast_gjr_garch(
    df: pd.DataFrame,
    return_col: str,
    test_dates: pd.DatetimeIndex,
    asset_name: str = "commodity",
) -> Dict[str, Any]:
    """
    Expanding-window GJR-GARCH(1,1) testing negative shock leverage asymmetry (gamma > 0 -> H6).
    Returns forecasts, full parameter table, and asymmetry leverage test stats.
    """
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)
    test_list = sorted(pd.to_datetime(test_dates).tolist())

    ret_series = pd.to_numeric(work[return_col], errors="coerce")
    is_decimal = float(ret_series.dropna().abs().median() or 1.0) < 0.2
    scale = 100.0 if is_decimal else 1.0

    preds: List[float] = []
    gamma_info: Dict[str, Any] = {}
    last_param_table: List[Dict[str, Any]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for dt in test_list:
            sub = ret_series[work["date"] < dt].dropna().values * scale
            if len(sub) < 25:
                preds.append(max(float(np.std(sub) / scale) if len(sub) > 1 else 1e-4, 1e-6))
                continue
            try:
                am = arch_model(sub, vol="Garch", p=1, o=1, q=1, mean="Constant", dist="normal")
                res = am.fit(disp="off", cov_type="robust", show_warning=False)
                fc_var = float(res.forecast(horizon=1, reindex=False).variance.values[-1, 0])
                fc_vol = np.sqrt(max(fc_var, 1e-10)) / scale
                last_param_table = _extract_arch_param_table(res, "GJR-GARCH(1,1)", asset_name)
                if "gamma[1]" in res.params:
                    gamma_info = {
                        "asset": asset_name,
                        "model": "GJR-GARCH(1,1)",
                        "gamma_1": round(float(res.params["gamma[1]"]), 5),
                        "gamma_se": round(float(res.std_err["gamma[1]"]), 5),
                        "gamma_tstat": round(float(res.tvalues["gamma[1]"]), 4),
                        "gamma_pvalue": round(float(res.pvalues["gamma[1]"]), 4),
                        "asymmetric_leverage_significant": bool(res.pvalues["gamma[1]"] < 0.05),
                        "cov_type": "Bollerslev-Wooldridge Robust QMLE",
                    }
            except Exception:
                fc_vol = float(np.std(sub[-6:]) / scale)
            preds.append(max(float(fc_vol), 1e-6))

    return {
        "predictions": np.asarray(preds, dtype=np.float32),
        "leverage_test": gamma_info,
        "param_table": last_param_table,
    }
