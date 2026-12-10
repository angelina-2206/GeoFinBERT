"""
Conditional Safe-Haven & Hedge Analysis (Baur & Lucey 2010 / Draft.pdf Sec 2.3 & 4.2).
Tests whether Gold acts as an average hedge vs conditional safe haven relative to Crude Oil
and high-GPR / extreme VIX stress regimes.
"""

from typing import Any, Dict
import numpy as np
import pandas as pd
import statsmodels.api as sm


def test_baur_lucey_safe_haven(
    global_df: pd.DataFrame,
    stress_vix_quantile: float = 0.90,
    stress_gpr_quantile: float = 0.90,
    oil_drop_quantile: float = 0.10,
) -> Dict[str, Any]:
    """
    Estimate Baur-Lucey style conditional hedge/safe-haven model:
      R_gold,t = a + b0 * R_oil,t + b1 * R_oil,t * D_oil_crash + b2 * D_high_GPR + b3 * D_high_VIX + e_t
    """
    req = ["gold_ret_pct", "oil_ret_pct", "gpr_global", "vix"]
    if any(c not in global_df.columns for c in req):
        return {"status": "Missing columns"}
    sub = global_df[req].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(sub) < 30:
        return {"status": "Insufficient observations"}

    oil_q = sub["oil_ret_pct"].quantile(oil_drop_quantile)
    gpr_q = sub["gpr_global"].quantile(stress_gpr_quantile)
    vix_q = sub["vix"].quantile(stress_vix_quantile)

    sub["D_oil_crash"] = (sub["oil_ret_pct"] <= oil_q).astype(float)
    sub["R_oil_x_crash"] = sub["oil_ret_pct"] * sub["D_oil_crash"]
    sub["D_high_GPR"] = (sub["gpr_global"] >= gpr_q).astype(float)
    sub["D_high_VIX"] = (sub["vix"] >= vix_q).astype(float)

    X = sm.add_constant(sub[["oil_ret_pct", "R_oil_x_crash", "D_high_GPR", "D_high_VIX"]], has_constant="add")
    fit = sm.OLS(sub["gold_ret_pct"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})

    return {
        "n_obs": int(fit.nobs),
        "r_squared": round(float(fit.rsquared), 4),
        "hedge_coef_oil_ret": round(float(fit.params["oil_ret_pct"]), 4),
        "hedge_pvalue": round(float(fit.pvalues["oil_ret_pct"]), 4),
        "safe_haven_crash_interaction": round(float(fit.params["R_oil_x_crash"]), 4),
        "safe_haven_crash_pvalue": round(float(fit.pvalues["R_oil_x_crash"]), 4),
        "high_gpr_dummy_coef": round(float(fit.params["D_high_GPR"]), 4),
        "high_gpr_dummy_pvalue": round(float(fit.pvalues["D_high_GPR"]), 4),
        "high_vix_dummy_coef": round(float(fit.params["D_high_VIX"]), 4),
        "high_vix_dummy_pvalue": round(float(fit.pvalues["D_high_VIX"]), 4),
    }
