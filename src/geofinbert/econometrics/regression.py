"""
Country-Wise Econometric Regressions & Multivariate Multiple Regression (MMR)
(Part 6.3 & Draft.pdf Section 4.2, 5.2.1).
Exports full coefficient tables with Coef, Std Error, t-stat, p-value, 95% CI, Significance, N, R2.
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import statsmodels.api as sm


def _sig_stars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def fit_hac_ols(
    df: pd.DataFrame,
    y_col: str,
    x_cols: List[str],
    spec_name: str,
    country: str = "Global",
    hac_lags: int = 3,
    min_obs: int = 24,
) -> pd.DataFrame:
    """Estimate OLS with Newey-West HAC robust standard errors and return tidy coefficient table."""
    valid_x = [c for c in x_cols if c in df.columns and df[c].notna().sum() >= min_obs]
    sub = df[[y_col] + valid_x].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < min_obs or not valid_x:
        return pd.DataFrame()

    # Drop zero-variance predictors inside subsample
    non_const = [c for c in valid_x if sub[c].std(ddof=1) > 1e-10]
    if not non_const:
        return pd.DataFrame()

    y = sub[y_col].astype(float)
    X = sm.add_constant(sub[non_const].astype(float), has_constant="add")
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})

    ci = res.conf_int(alpha=0.05)
    rows = []
    for var_name in res.params.index:
        pval = float(res.pvalues[var_name])
        rows.append({
            "specification": spec_name,
            "country": country,
            "dependent_var": y_col,
            "variable": var_name,
            "coef": round(float(res.params[var_name]), 6),
            "std_err": round(float(res.bse[var_name]), 6),
            "t_stat": round(float(res.tvalues[var_name]), 4),
            "p_value": round(pval, 4),
            "ci_95_low": round(float(ci.loc[var_name, 0]), 6),
            "ci_95_high": round(float(ci.loc[var_name, 1]), 6),
            "significance": _sig_stars(pval),
            "n_obs": int(res.nobs),
            "r_squared": round(float(res.rsquared), 4),
            "adj_r_squared": round(float(res.rsquared_adj), 4),
            "f_stat": round(float(res.fvalue), 4) if res.fvalue is not None else np.nan,
            "cov_type": f"Newey-West HAC (maxlags={hac_lags})",
        })
    return pd.DataFrame(rows)


def run_country_wise_regressions(
    country_df: pd.DataFrame,
    global_df: Optional[pd.DataFrame] = None,
    hac_lags: int = 3,
) -> pd.DataFrame:
    """
    Estimate separate Oil and Gold country-wise regressions across all 11 BRICS+ economies
    using Draft.pdf Section 4.2 & 5.2.1 baseline and supplementary (GPRT vs GPRA) specs.
    """
    df = country_df.copy()
    if global_df is not None:
        extra_s = [c for c in ("us_sent_mean", "uk_sent_mean") if c in global_df.columns and c not in df.columns]
        if extra_s:
            df = df.merge(global_df[["date"] + extra_s], on="date", how="left")

    all_tables: List[pd.DataFrame] = []
    for country, g in df.groupby("country"):
        g = g.sort_values("date").copy()
        macro_controls = ["inflation_yoy", "fx_log_change_pct", "interest_rate", "vix", "dxy_ret_pct", "epu_us"]

        for comm_label, y_col in [("Gold", "gold_pct_return"), ("Oil", "oil_pct_return")]:
            if y_col not in g.columns:
                continue
            # Spec 1: Country GPR + Macro + Global (Primary baseline)
            t1 = fit_hac_ols(g, y_col, ["country_gpr"] + macro_controls, f"{comm_label}_CountryGPR_Macro", str(country), hac_lags)
            # Spec 2: GPRT separate (avoids multicollinearity with GPR/GPRA per Sec 5.2.1)
            t2 = fit_hac_ols(g, y_col, ["gprt"] + macro_controls, f"{comm_label}_GPRT_Macro", str(country), hac_lags)
            # Spec 3: GPRA separate
            t3 = fit_hac_ols(g, y_col, ["gpra"] + macro_controls, f"{comm_label}_GPRA_Macro", str(country), hac_lags)
            # Spec 4: Extended with Sovereign Risk (where available) & US/UK Sentiment
            t4 = fit_hac_ols(
                g, y_col,
                ["country_gpr"] + macro_controls + ["sovereign_risk_spread", "us_sent_mean", "uk_sent_mean"],
                f"{comm_label}_Extended_SR_Sentiment", str(country), hac_lags
            )
            for t in (t1, t2, t3, t4):
                if not t.empty:
                    all_tables.append(t)

    return pd.concat(all_tables, ignore_index=True) if all_tables else pd.DataFrame()


def run_global_mmr_and_spillover_regressions(global_df: pd.DataFrame, hac_lags: int = 3) -> pd.DataFrame:
    """
    Estimate Draft.pdf Section 4.2 Multivariate Multiple Regression (MMR) system equations,
    reverse oil-to-GPR feedback, and cross-commodity oil-to-gold spillovers on G_t.
    """
    df = global_df.sort_values("date").copy()
    df["oil_ret_lag1"] = df["oil_ret_pct"].shift(1)
    df["gold_ret_lag1"] = df["gold_ret_pct"].shift(1)
    df["gpr_lag1"] = df["gpr_global"].shift(1)

    controls = ["vix", "dxy_ret_pct", "epu_us"]
    sent_cols = [c for c in ("us_sent_mean", "uk_sent_mean") if c in df.columns]

    specs = [
        ("MMR_Oil_GPR_Controls", "oil_ret_pct", ["gpr_global"] + sent_cols + controls),
        ("MMR_Gold_GPR_Controls", "gold_ret_pct", ["gpr_global"] + sent_cols + controls),
        ("MMR_OilVol_GPR_Controls", "oil_rv_monthly", ["gpr_global"] + sent_cols + controls),
        ("MMR_GoldVol_GPR_Controls", "gold_rv_monthly", ["gpr_global"] + sent_cols + controls),
        ("Spillover_Oil_to_Gold", "gold_ret_pct", ["oil_ret_pct", "oil_ret_lag1", "gpr_global"] + sent_cols + controls),
        ("Feedback_Oil_to_GPR", "gpr_global", ["gpr_lag1", "oil_ret_lag1", "gold_ret_lag1", "vix", "epu_us"]),
    ]
    tables = []
    for name, y_c, x_c in specs:
        if y_c in df.columns:
            t = fit_hac_ols(df, y_c, x_c, spec_name=name, country="Global_G_t", hac_lags=hac_lags)
            if not t.empty:
                tables.append(t)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
