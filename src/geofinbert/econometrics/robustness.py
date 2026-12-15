"""
Econometric Robustness, Structural Break (Chow / Sup-F), and Hypothesis H4/H5
Coefficient-Equality Wald Tests (Draft.pdf Hypotheses H4 & H5).
"""

from typing import Any, Dict, List
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from geofinbert.econometrics.regression import fit_hac_ols


def winsorize_series(s: pd.Series, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.Series:
    """Winsorize series at lower and upper empirical quantiles."""
    return s.clip(lower=s.quantile(lower_q), upper=s.quantile(upper_q))


def run_econometric_robustness_checks(
    global_df: pd.DataFrame,
    y_col: str = "oil_ret_pct",
    x_cols: List[str] = None,
    hac_lags: int = 3,
) -> pd.DataFrame:
    """Compare Full Sample vs Pre-2020 vs Post-2020 and 1%/99% Winsorized regressions (all HAC)."""
    feats = x_cols or [c for c in ("gpr_global", "vix", "dxy_ret_pct", "epu_us", "us_sent_mean", "uk_sent_mean") if c in global_df.columns]
    df = global_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    w_df = df.copy()
    for c in [y_col] + feats:
        if c in w_df.columns:
            w_df[c] = winsorize_series(pd.to_numeric(w_df[c], errors="coerce"))

    checks = [
        ("Full_Sample", df),
        ("Pre2020_Subsample", df[df["date"] < "2020-01-01"]),
        ("Post2020_Subsample", df[df["date"] >= "2020-01-01"]),
        ("Winsorized_1_99", w_df),
    ]
    tables = []
    for label, sub in checks:
        t = fit_hac_ols(sub, y_col, feats, spec_name=f"Robust_{y_col}_{label}", country="Global", hac_lags=hac_lags)
        if not t.empty:
            tables.append(t)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def run_gold_gpr_structural_break_tests(
    global_df: pd.DataFrame,
    break_dates: tuple = ("2020-01-01", "2022-02-01"),
    hac_lags: int = 3,
) -> Dict[str, Any]:
    """
    Formal Chow Structural-Break Tests & Quandt-Andrews Sup-F scan for the Gold GPR relationship:
      gold_ret_pct = const + b1*gpr_global + b2*vix + b3*dxy_ret_pct + b4*epu_us + e
    Tests both (a) full parameter vector Chow F-test at 2020-01-01 / 2022-02-01 and
    (b) targeted GPR slope-shift interaction (D_post * gpr_global) with HAC SEs.
    """
    req = ["date", "gold_ret_pct", "gpr_global", "vix", "dxy_ret_pct", "epu_us"]
    avail = [c for c in req if c in global_df.columns]
    sub = global_df[avail].replace([np.inf, -np.inf], np.nan).dropna().copy()
    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub.sort_values("date").reset_index(drop=True)
    x_cols = [c for c in ("gpr_global", "vix", "dxy_ret_pct", "epu_us") if c in sub.columns]
    if len(sub) < 50:
        return {"status": "Insufficient observations"}

    X_full = sm.add_constant(sub[x_cols].astype(float), has_constant="add")
    y_full = sub["gold_ret_pct"].astype(float)
    fit_pooled = sm.OLS(y_full, X_full).fit()
    rss_pooled = float(np.sum(fit_pooled.resid ** 2))
    k = X_full.shape[1]
    n = len(sub)

    chow_rows = []
    for bd in break_dates:
        dt_b = pd.Timestamp(bd)
        m1 = sub["date"] < dt_b
        m2 = sub["date"] >= dt_b
        if m1.sum() <= k + 5 or m2.sum() <= k + 5:
            continue
        f1 = sm.OLS(y_full[m1], X_full[m1]).fit()
        f2 = sm.OLS(y_full[m2], X_full[m2]).fit()
        rss_split = float(np.sum(f1.resid ** 2) + np.sum(f2.resid ** 2))
        num = (rss_pooled - rss_split) / k
        den = rss_split / max(n - 2 * k, 1)
        chow_f = num / max(den, 1e-12)
        chow_p = float(stats.f.sf(chow_f, dfn=k, dfd=max(n - 2 * k, 1)))

        # Targeted HAC slope-shift test for GPR specifically
        sub_int = sub[x_cols].copy()
        sub_int["D_post"] = m2.astype(float)
        sub_int["D_post_x_gpr"] = sub_int["D_post"] * sub_int["gpr_global"]
        X_i = sm.add_constant(sub_int.astype(float), has_constant="add")
        fit_i = sm.OLS(y_full, X_i).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})

        chow_rows.append({
            "test_type": "Chow_Break_Test",
            "break_date": bd,
            "n_pre": int(m1.sum()),
            "n_post": int(m2.sum()),
            "chow_f_stat": round(float(chow_f), 4),
            "chow_p_value": round(chow_p, 4),
            "gpr_coef_pre": round(float(f1.params["gpr_global"]), 6),
            "gpr_coef_post": round(float(f2.params["gpr_global"]), 6),
            "hac_slope_shift_coef": round(float(fit_i.params["D_post_x_gpr"]), 6),
            "hac_slope_shift_t": round(float(fit_i.tvalues["D_post_x_gpr"]), 4),
            "hac_slope_shift_p": round(float(fit_i.pvalues["D_post_x_gpr"]), 4),
            "break_significant_5pct": bool(chow_p < 0.05 or fit_i.pvalues["D_post_x_gpr"] < 0.05),
        })

    # Quandt-Andrews Sup-F interior scan (15%..85%)
    lo_i = max(k + 5, int(0.15 * n))
    hi_i = min(n - k - 5, int(0.85 * n))
    best_f, best_dt = -1.0, None
    for idx in range(lo_i, hi_i):
        f_a = sm.OLS(y_full.iloc[:idx], X_full.iloc[:idx]).fit()
        f_b = sm.OLS(y_full.iloc[idx:], X_full.iloc[idx:]).fit()
        rss_s = float(np.sum(f_a.resid ** 2) + np.sum(f_b.resid ** 2))
        f_val = ((rss_pooled - rss_s) / k) / max(rss_s / max(n - 2 * k, 1), 1e-12)
        if f_val > best_f:
            best_f = float(f_val)
            best_dt = str(sub["date"].iloc[idx].date())

    return {
        "chow_tests": pd.DataFrame(chow_rows),
        "quandt_sup_f": {
            "sup_f_stat": round(best_f, 4) if best_dt else None,
            "estimated_break_date": best_dt,
            "n_obs": int(n),
        },
    }


def _stacked_sur_wald_equality(
    df: pd.DataFrame,
    y1_col: str,
    y2_col: str,
    x_cols: List[str],
    test_var: str = "gpr_global",
    standardize_y: bool = True,
    hac_lags: int = 3,
) -> Dict[str, Any]:
    """
    Joint stacked regression with period-clustered / HAC covariance to formally test
    cross-equation coefficient equality H0: beta_1(test_var) == beta_2(test_var).
    """
    valid_x = [c for c in x_cols if c in df.columns]
    cols = [y1_col, y2_col] + valid_x
    sub = df[cols].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    if len(sub) < 30 or test_var not in valid_x:
        return {"status": "Insufficient observations"}

    y1 = sub[y1_col].astype(float)
    y2 = sub[y2_col].astype(float)
    if standardize_y:
        y1 = (y1 - y1.mean()) / max(y1.std(ddof=1), 1e-8)
        y2 = (y2 - y2.mean()) / max(y2.std(ddof=1), 1e-8)

    X = sm.add_constant(sub[valid_x].astype(float), has_constant="add")
    if standardize_y:
        # Standardize test_var too for clean unit-free magnitude comparison
        X_s = sub[valid_x].astype(float).copy()
        for c in valid_x:
            X_s[c] = (X_s[c] - X_s[c].mean()) / max(X_s[c].std(ddof=1), 1e-8)
        X = sm.add_constant(X_s, has_constant="add")

    n = len(sub)
    p = X.shape[1]
    y_stack = np.concatenate([y1.values, y2.values])
    # Block-diagonal stacked design matrix [ [X, 0], [0, X] ]
    X_top = np.hstack([X.values, np.zeros_like(X.values)])
    X_bot = np.hstack([np.zeros_like(X.values), X.values])
    X_stack = np.vstack([X_top, X_bot])
    groups = np.concatenate([np.arange(n), np.arange(n)])

    fit_joint = sm.OLS(y_stack, X_stack).fit(cov_type="cluster", cov_kwds={"groups": groups})
    j_idx = list(X.columns).index(test_var)
    R = np.zeros((1, 2 * p))
    R[0, j_idx] = 1.0
    R[0, p + j_idx] = -1.0
    wres = fit_joint.wald_test(R, scalar=True)

    b1 = float(fit_joint.params[j_idx])
    b2 = float(fit_joint.params[p + j_idx])
    return {
        "y1": y1_col,
        "y2": y2_col,
        "test_variable": test_var,
        "standardized": standardize_y,
        "n_paired_months": int(n),
        "beta_y1": round(b1, 5),
        "beta_y2": round(b2, 5),
        "diff_beta1_minus_beta2": round(b1 - b2, 5),
        "wald_chi2": round(float(wres.statistic), 4),
        "p_value": round(float(wres.pvalue), 4),
        "reject_equality_5pct": bool(wres.pvalue < 0.05),
    }


def run_h4_h5_coefficient_equality_tests(global_df: pd.DataFrame) -> pd.DataFrame:
    """
    Formal Hypothesis H4 & H5 Coefficient-Equality Tests:
      - H4: Standardized GPR effect on Oil Realized Volatility vs Oil Price Level & Oil Returns
      - H5: GPR effect on Gold Returns vs Oil Returns (both raw % points and standardized SD units)
    """
    controls = [c for c in ("gpr_global", "vix", "dxy_ret_pct", "epu_us") if c in global_df.columns]
    tests = [
        ("H4_OilVol_vs_OilPrice_Std", _stacked_sur_wald_equality(global_df, "oil_rv_monthly", "oil_price", controls, standardize_y=True)),
        ("H4_OilVol_vs_OilRet_Std", _stacked_sur_wald_equality(global_df, "oil_rv_monthly", "oil_ret_pct", controls, standardize_y=True)),
        ("H5_GoldRet_vs_OilRet_Raw", _stacked_sur_wald_equality(global_df, "gold_ret_pct", "oil_ret_pct", controls, standardize_y=False)),
        ("H5_GoldRet_vs_OilRet_Std", _stacked_sur_wald_equality(global_df, "gold_ret_pct", "oil_ret_pct", controls, standardize_y=True)),
    ]
    rows = []
    for name, res in tests:
        res_copy = dict(res)
        res_copy["hypothesis_test"] = name
        rows.append(res_copy)
    return pd.DataFrame(rows)
