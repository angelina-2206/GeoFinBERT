"""
Regression Residual & Collinearity Diagnostics (Part 6.3):
  - Variance Inflation Factor (VIF)
  - Breusch-Godfrey Serial Correlation test
  - Breusch-Pagan Heteroskedasticity test
  - Jarque-Bera Normality test
"""

from typing import Dict, List
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera


def run_regression_diagnostics(df: pd.DataFrame, y_col: str, x_cols: List[str], nlags: int = 2) -> Dict[str, object]:
    """Run residual diagnostic suite + VIF on an OLS specification."""
    valid_x = [c for c in x_cols if c in df.columns]
    sub = df[[y_col] + valid_x].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < 25 or not valid_x:
        return {"n_obs": int(len(sub)), "status": "Insufficient observations"}

    y = sub[y_col].astype(float)
    X = sm.add_constant(sub[valid_x].astype(float), has_constant="add")
    fit = sm.OLS(y, X).fit()

    bg_lm, bg_p, _, _ = acorr_breusch_godfrey(fit, nlags=nlags)
    bp_lm, bp_p, _, _ = het_breuschpagan(fit.resid, X)
    jb_stat, jb_p, _, _ = jarque_bera(fit.resid)

    vifs = {}
    if len(valid_x) >= 2:
        X_mat = X.values
        for idx, name in enumerate(X.columns):
            if name == "const":
                continue
            try:
                vifs[name] = round(float(variance_inflation_factor(X_mat, idx)), 3)
            except Exception:
                vifs[name] = np.nan

    return {
        "n_obs": int(fit.nobs),
        "breusch_godfrey_stat": round(float(bg_lm), 4),
        "breusch_godfrey_p": round(float(bg_p), 4),
        "breusch_pagan_stat": round(float(bp_lm), 4),
        "breusch_pagan_p": round(float(bp_p), 4),
        "jarque_bera_stat": round(float(jb_stat), 4),
        "jarque_bera_p": round(float(jb_p), 4),
        "vifs": vifs,
    }
