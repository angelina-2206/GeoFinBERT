"""
Panel Econometric Estimators for 11 BRICS+ Economies (Part 6.3).
Implements Fixed Effects (within entity demeaned + clustered SEs),
Random Effects (Swamy-Arora / entity-mean GLS), and formal Hausman test.
"""

from typing import Any, Dict, List
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm


def run_panel_fe_re_hausman(
    country_df: pd.DataFrame,
    y_col: str,
    x_cols: List[str],
    spec_name: str = "Panel_BRICS",
) -> Dict[str, Any]:
    """
    Estimate Country Fixed Effects (with clustered SEs by country) and Random Effects,
    plus formal Hausman specification test comparing FE vs RE consistency.
    """
    valid_x = [c for c in x_cols if c in country_df.columns]
    sub = country_df[["country", "date", y_col] + valid_x].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(sub) < 40 or sub["country"].nunique() < 2:
        return {"coefficients": pd.DataFrame(), "hausman": {"status": "Insufficient panel rows"}}

    # Demean within entity for Fixed Effects
    sub_fe = sub.copy()
    for c in [y_col] + valid_x:
        sub_fe[c] = sub_fe[c] - sub_fe.groupby("country")[c].transform("mean")

    # Drop entity-invariant regressors if any
    varying_x = [c for c in valid_x if sub_fe[c].std(ddof=1) > 1e-10]
    if not varying_x:
        return {"coefficients": pd.DataFrame(), "hausman": {"status": "No time-varying regressors"}}

    N_entities = sub["country"].nunique()
    K = len(varying_x)

    fe_fit = sm.OLS(sub_fe[y_col].values, sub_fe[varying_x].values).fit(
        cov_type="cluster", cov_kwds={"groups": sub["country"].values}
    )
    # Degrees-of-freedom adjustment for N entity fixed effects
    fe_cov_unclustered = fe_fit.cov_params()
    try:
        fe_ols_raw = sm.OLS(sub_fe[y_col].values, sub_fe[varying_x].values).fit()
        dof_scale = (len(sub) - K) / max(len(sub) - N_entities - K, 1)
        V_fe = fe_ols_raw.cov_params() * dof_scale
    except Exception:
        V_fe = fe_fit.cov_params()

    # Random Effects quasi-demeaning: theta = 1 - sqrt(sigma_e^2 / (sigma_e^2 + T_bar * sigma_u^2))
    resid_within = sub_fe[y_col].values - sub_fe[varying_x].values @ fe_fit.params
    sigma_e2 = float(np.sum(resid_within ** 2) / max(len(sub) - N_entities - K, 1))
    entity_means = sub.groupby("country")[[y_col] + varying_x].mean()
    between_fit = sm.OLS(entity_means[y_col].values, sm.add_constant(entity_means[varying_x].values)).fit()
    T_bar = float(len(sub) / N_entities)
    sigma_u2 = max(float(np.var(between_fit.resid, ddof=1)) - sigma_e2 / max(T_bar, 1.0), 1e-8)
    theta = 1.0 - np.sqrt(sigma_e2 / max(sigma_e2 + T_bar * sigma_u2, 1e-10))

    sub_re = sub.copy()
    for c in [y_col] + varying_x:
        sub_re[c] = sub_re[c] - theta * sub_re.groupby("country")[c].transform("mean")
    re_fit = sm.OLS(sub_re[y_col].values, sm.add_constant(sub_re[varying_x].values)).fit(
        cov_type="cluster", cov_kwds={"groups": sub["country"].values}
    )
    re_raw = sm.OLS(sub_re[y_col].values, sm.add_constant(sub_re[varying_x].values)).fit()

    # Hausman H = (b_FE - b_RE)' (V_FE - V_RE)^-1 (b_FE - b_RE)
    b_fe = fe_fit.params
    b_re = re_raw.params[1:]
    V_re = re_raw.cov_params()[1:, 1:]
    diff_b = b_fe - b_re
    V_diff = V_fe - V_re
    try:
        inv_v = np.linalg.pinv(V_diff)
        h_stat = float(max(0.0, diff_b.T @ inv_v @ diff_b))
        h_pval = float(stats.chi2.sf(h_stat, df=K))
        hausman_rec = "Fixed Effects preferred" if h_pval < 0.05 else "Random Effects not rejected"
    except Exception:
        h_stat, h_pval, hausman_rec = np.nan, np.nan, "Inconclusive"

    rows = []
    for i, cname in enumerate(varying_x):
        rows.append({
            "specification": spec_name,
            "dependent_var": y_col,
            "variable": cname,
            "fe_coef": round(float(fe_fit.params[i]), 6),
            "fe_cluster_se": round(float(fe_fit.bse[i]), 6),
            "fe_pvalue": round(float(fe_fit.pvalues[i]), 4),
            "re_coef": round(float(re_fit.params[i + 1]), 6),
            "re_cluster_se": round(float(re_fit.bse[i + 1]), 6),
            "re_pvalue": round(float(re_fit.pvalues[i + 1]), 4),
            "n_obs": int(len(sub)),
            "n_countries": int(N_entities),
            "within_r2": round(float(fe_fit.rsquared), 4),
        })

    return {
        "coefficients": pd.DataFrame(rows),
        "hausman": {
            "specification": spec_name,
            "hausman_chi2": round(h_stat, 4) if pd.notna(h_stat) else np.nan,
            "df": K,
            "p_value": round(h_pval, 4) if pd.notna(h_pval) else np.nan,
            "recommendation": hausman_rec,
        },
    }
