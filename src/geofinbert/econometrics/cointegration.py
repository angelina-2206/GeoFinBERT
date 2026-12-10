"""
Cointegration, VARX, Granger Causality, SVARX, IRF, FEVD & VECM (Draft.pdf Sec 4.2 & Part 6).
"""

import warnings
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR, VECM
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen


def test_engle_granger_and_johansen(
    df: pd.DataFrame,
    level_cols: List[str],
    det_order: int = 0,
    k_ar_diff: int = 2,
) -> Dict[str, Any]:
    """Run Engle-Granger bivariate tests and Johansen multivariate trace cointegration test."""
    valid = [c for c in level_cols if c in df.columns]
    sub = df[valid].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < 35 or len(valid) < 2:
        return {"status": "Insufficient observations"}

    eg_pairs = []
    if len(valid) >= 2:
        t_stat, p_val, _ = coint(sub[valid[0]], sub[valid[1]])
        eg_pairs.append({
            "pair": f"{valid[0]} ~ {valid[1]}",
            "eg_tau_stat": round(float(t_stat), 4),
            "p_value": round(float(p_val), 4),
            "cointegrated_5pct": bool(p_val < 0.05),
        })

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jres = coint_johansen(sub.values, det_order=det_order, k_ar_diff=k_ar_diff)

    johansen_rows = []
    for r in range(len(valid)):
        johansen_rows.append({
            "rank_h0": f"r <= {r}",
            "trace_stat": round(float(jres.lr1[r]), 4),
            "crit_5pct": round(float(jres.cvt[r, 1]), 4),
            "reject_5pct": bool(jres.lr1[r] > jres.cvt[r, 1]),
        })

    return {
        "n_obs": int(len(sub)),
        "engle_granger": eg_pairs,
        "johansen_trace": johansen_rows,
    }


def estimate_varx_svarx_system(
    df: pd.DataFrame,
    endog_cols: List[str],
    exog_cols: Optional[List[str]] = None,
    maxlags: int = 3,
    irf_periods: int = 12,
) -> Dict[str, Any]:
    """
    Estimate VARX system Y_t = c + sum(A_i Y_{t-i}) + B M_t + e_t (Draft.pdf Eq. 1)
    and compute Granger causality matrix, orthogonalized IRF (Cholesky SVARX), and FEVD.
    """
    valid_y = [c for c in endog_cols if c in df.columns]
    valid_x = [c for c in (exog_cols or []) if c in df.columns]
    sub = df[valid_y + valid_x].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < 40 or len(valid_y) < 2:
        return {"status": "Insufficient observations"}

    endog = sub[valid_y].astype(float)
    exog = sub[valid_x].astype(float) if valid_x else None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = VAR(endog, exog=exog)
        lag_order = min(maxlags, max(1, len(sub) // 15))
        try:
            sel = model.select_order(maxlags=lag_order)
            opt_lag = max(1, int(sel.aic or 1))
        except Exception:
            opt_lag = 1
        res = model.fit(opt_lag)

    granger_rows = []
    for target in valid_y:
        for cause in valid_y:
            if target == cause:
                continue
            try:
                gc = res.test_causality(target, [cause], kind="f")
                granger_rows.append({
                    "caused_variable": target,
                    "causing_variable": cause,
                    "lag": opt_lag,
                    "f_stat": round(float(gc.test_statistic), 4),
                    "p_value": round(float(gc.pvalue), 4),
                    "significant_5pct": bool(gc.pvalue < 0.05),
                })
            except Exception:
                pass

    irf_obj = res.irf(irf_periods)
    fevd_obj = res.fevd(irf_periods)

    # Export orthogonalized IRF values safely
    orth_irf = irf_obj.orth_irfs  # [periods+1, K, K]
    irf_summary = {}
    for i, resp_col in enumerate(valid_y):
        for j, shock_col in enumerate(valid_y):
            irf_summary[f"{shock_col}__to__{resp_col}"] = [round(float(x), 5) for x in orth_irf[:, i, j]]

    return {
        "n_obs": int(res.nobs),
        "selected_lag": opt_lag,
        "aic": round(float(res.aic), 4),
        "granger_causality": pd.DataFrame(granger_rows),
        "orth_irf": irf_summary,
        "fevd_last_horizon": fevd_obj.decomp[:, -1, :].round(4).tolist() if hasattr(fevd_obj, "decomp") else [],
        "endog_cols": valid_y,
    }
