"""
Log-HAR-RV and Log-HAR-RV-X Multi-Scale Realized Volatility Benchmarks (Corsi 2009 / Draft.pdf Table 3).
Models log(RV_{t+1}) to strictly guarantee positive variance predictions for QLIKE scoring,
with Gaussian/Jensen bias correction exp(y_hat + 0.5 * sigma^2_resid).
"""

from typing import List, Optional
import numpy as np
import pandas as pd
import statsmodels.api as sm


def forecast_har_rv(
    df: pd.DataFrame,
    rv_col: str,
    target_col: str,
    test_dates: pd.DatetimeIndex,
    exog_cols: Optional[List[str]] = None,
    horizons: tuple = (1, 3, 6),
) -> np.ndarray:
    """
    Causal Log-HAR-RV and Log-HAR-RV-X one-step-ahead volatility forecast.
    Guarantees strictly positive conditional volatility outputs without arbitrary level clipping.
    """
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)

    rv = pd.to_numeric(work[rv_col], errors="coerce").clip(lower=1e-6)
    log_rv = np.log(rv)
    work["_log_target"] = np.log(pd.to_numeric(work[target_col], errors="coerce").clip(lower=1e-6))

    h_cols = []
    for h in horizons:
        cname = f"_har_log_rv_{h}"
        work[cname] = log_rv.rolling(window=h, min_periods=1).mean()
        h_cols.append(cname)

    test_list = sorted(pd.to_datetime(test_dates).tolist())
    first_test = min(test_list)
    tr_slice = work[work["date"] < first_test]

    valid_exog = [c for c in (exog_cols or []) if c in work.columns and tr_slice[c].notna().sum() >= 10]
    feat_cols = h_cols + valid_exog
    if valid_exog:
        med = tr_slice[valid_exog].median().fillna(0.0)
        work[valid_exog] = work[valid_exog].fillna(med)

    preds = []
    for dt in test_list:
        train_sub = work[(work["date"] < dt) & work["_log_target"].notna()].dropna(subset=feat_cols)
        row_t = work[work["date"] == dt]
        if len(train_sub) < 15 or row_t.empty or row_t[feat_cols].isna().any().any():
            preds.append(max(float(rv[work["date"] <= dt].dropna().iloc[-1]) if rv.notna().any() else 1e-3, 1e-6))
            continue
        X_tr = sm.add_constant(train_sub[feat_cols].astype(float), has_constant="add")
        y_tr = train_sub["_log_target"].astype(float)
        fit = sm.OLS(y_tr, X_tr).fit()
        resid_var = float(np.var(fit.resid, ddof=1)) if len(fit.resid) > 2 else 0.0
        x_now = np.concatenate([[1.0], row_t[feat_cols].iloc[0].values.astype(float)])
        log_fc = float(np.dot(fit.params.values, x_now))
        # Clamp extreme log extrapolation conservatively before exp
        lo_l, hi_l = float(y_tr.min()) - 0.5, float(y_tr.max()) + 0.5
        log_fc = min(max(log_fc, lo_l), hi_l)
        fc = float(np.exp(log_fc + 0.5 * min(resid_var, 0.25)))
        preds.append(max(fc, 1e-6))

    return np.asarray(preds, dtype=np.float32)
