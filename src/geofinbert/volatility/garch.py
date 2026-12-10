"""
GARCH(1,1), ARIMA-GARCH, and EGARCH Volatility Models (Draft.pdf Table 3 & Hypothesis H6).
"""

from typing import Any, Dict, List
import warnings
import numpy as np
import pandas as pd
from arch import arch_model


def forecast_garch_family(
    df: pd.DataFrame,
    return_col: str,
    test_dates: pd.DatetimeIndex,
    vol_type: str = "GARCH",
    mean_type: str = "Constant",
    lags: int = 1,
) -> Dict[str, Any]:
    """
    Expanding-window one-step-ahead volatility forecast using `GARCH(1,1)`,
    `ARIMA-GARCH(1,1)` (`mean='AR'`), or `EGARCH(1,1)` (tests asymmetric response H6).
    Assumes returns are already in percentage scale (`100 * dln P`); scales safely if decimal.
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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for dt in test_list:
            sub = ret_series[work["date"] < dt].dropna().values * scale
            if len(sub) < 25:
                preds.append(max(float(np.std(sub) / scale) if len(sub) > 1 else 1e-4, 1e-6))
                continue
            try:
                if vol_type.upper() == "EGARCH":
                    am = arch_model(sub, vol="EGARCH", p=1, o=1, q=1, mean=mean_type, lags=lags if mean_type == "AR" else 0, dist="normal")
                else:
                    am = arch_model(sub, vol="Garch", p=1, o=0, q=1, mean=mean_type, lags=lags if mean_type == "AR" else 0, dist="normal")
                res = am.fit(disp="off", show_warning=False)
                fc_var = float(res.forecast(horizon=1, reindex=False).variance.values[-1, 0])
                fc_vol = np.sqrt(max(fc_var, 1e-10)) / scale
                last_params = {k: round(float(v), 5) for k, v in res.params.items()}
            except Exception:
                fc_vol = float(np.std(sub[-6:]) / scale)
            preds.append(max(fc_vol, 1e-6))

    return {
        "predictions": np.asarray(preds, dtype=np.float32),
        "last_params": last_params,
        "model_label": f"{mean_type}-{vol_type}",
    }
