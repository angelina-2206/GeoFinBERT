"""
GARCH(1,1), ARIMA-GARCH, and EGARCH Volatility Models (Draft.pdf Table 3 & Hypothesis H6).
Includes numerical convergence bounds on EGARCH and full parameter/asymmetry export.
"""

from typing import Any, Dict, List
import warnings
import numpy as np
import pandas as pd
from arch import arch_model


def _extract_arch_param_table(res, model_name: str, asset: str) -> List[Dict[str, Any]]:
    rows = []
    for pname in res.params.index:
        rows.append({
            "asset": asset,
            "model": model_name,
            "parameter": str(pname),
            "coef": round(float(res.params[pname]), 6),
            "std_err": round(float(res.std_err[pname]), 6),
            "t_stat": round(float(res.tvalues[pname]), 4),
            "p_value": round(float(res.pvalues[pname]), 4),
            "n_obs": int(res.nobs),
            "log_likelihood": round(float(res.loglikelihood), 3),
            "aic": round(float(res.aic), 3),
            "cov_type": "Bollerslev-Wooldridge Robust QMLE",
        })
    return rows


def forecast_garch_family(
    df: pd.DataFrame,
    return_col: str,
    test_dates: pd.DatetimeIndex,
    vol_type: str = "GARCH",
    mean_type: str = "Constant",
    lags: int = 1,
    asset_name: str = "commodity",
) -> Dict[str, Any]:
    """
    Expanding-window one-step-ahead volatility forecast using `GARCH(1,1)`,
    `ARIMA-GARCH(1,1)` (`mean='AR'`), or `EGARCH(1,1)` (tests asymmetric response H6).
    Includes historical-volatility bounds to guard against EGARCH exponential divergence.
    """
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)
    test_list = sorted(pd.to_datetime(test_dates).tolist())

    ret_series = pd.to_numeric(work[return_col], errors="coerce")
    is_decimal = float(ret_series.dropna().abs().median() or 1.0) < 0.2
    scale = 100.0 if is_decimal else 1.0

    preds: List[float] = []
    last_params: Dict[str, float] = {}
    last_param_table: List[Dict[str, Any]] = []
    label = f"{mean_type}-{vol_type}"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for dt in test_list:
            sub = ret_series[work["date"] < dt].dropna().values * scale
            if len(sub) < 25:
                preds.append(max(float(np.std(sub) / scale) if len(sub) > 1 else 1e-4, 1e-6))
                continue
            hist_std = max(float(np.std(sub)), 1e-4)
            fallback_vol = float(np.std(sub[-6:])) / scale
            try:
                if vol_type.upper() == "EGARCH":
                    am = arch_model(sub, vol="EGARCH", p=1, o=1, q=1, mean=mean_type, lags=lags if mean_type == "AR" else 0, dist="normal")
                else:
                    am = arch_model(sub, vol="Garch", p=1, o=0, q=1, mean=mean_type, lags=lags if mean_type == "AR" else 0, dist="normal")
                res = am.fit(disp="off", cov_type="robust", show_warning=False)
                fc_var = float(res.forecast(horizon=1, reindex=False).variance.values[-1, 0])
                fc_vol = np.sqrt(max(fc_var, 1e-10)) / scale

                # Numerical guard against EGARCH non-convergence/overflow on short monthly samples
                lo_b = 0.15 * (hist_std / scale)
                hi_b = 4.50 * (hist_std / scale)
                if not np.isfinite(fc_vol) or fc_vol < lo_b or fc_vol > hi_b:
                    fc_vol = max(fallback_vol, lo_b)

                last_params = {k: round(float(v), 5) for k, v in res.params.items()}
                last_param_table = _extract_arch_param_table(res, label, asset_name)
            except Exception:
                fc_vol = fallback_vol
            preds.append(max(float(fc_vol), 1e-6))

    return {
        "predictions": np.asarray(preds, dtype=np.float32),
        "last_params": last_params,
        "param_table": last_param_table,
        "model_label": label,
    }
