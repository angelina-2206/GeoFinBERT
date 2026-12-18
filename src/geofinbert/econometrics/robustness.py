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
    Joint stacked 2-equation SUR system with Bartlett kernel HAC covariance (`maxlags=hac_lags`)
    across paired cross-equation moment vectors (equivalent to SUR kernel HAC), testing
    H0: beta_1(test_var) == beta_2(test_var). Also reports month-clustered (lag=0) Wald stats.
    """
    valid_x = [c for c in x_cols if c in df.columns]
    cols = [y1_col, y2_col] + valid_x
    sub = df[cols].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    if len(sub) < 30 or test_var not in valid_x:
        return {"status": "Insufficient observations"}

    y1 = sub[y1_col].astype(float)
    y2 = sub[y2_col].astype(float)
    X_raw = sub[valid_x].astype(float).copy()
    if standardize_y:
        y1 = (y1 - y1.mean()) / max(y1.std(ddof=1), 1e-8)
        y2 = (y2 - y2.mean()) / max(y2.std(ddof=1), 1e-8)
        for c in valid_x:
            X_raw[c] = (X_raw[c] - X_raw[c].mean()) / max(X_raw[c].std(ddof=1), 1e-8)

    X = sm.add_constant(X_raw, has_constant="add")
    X_mat = X.values
    n, p = X_mat.shape
    y_stack = np.concatenate([y1.values, y2.values])
    X_stack = np.block([[X_mat, np.zeros_like(X_mat)], [np.zeros_like(X_mat), X_mat]])
    groups = np.concatenate([np.arange(n), np.arange(n)])

    # Contemporaneous cross-equation cluster (lag=0 SUR)
    fit_cluster = sm.OLS(y_stack, X_stack).fit(cov_type="cluster", cov_kwds={"groups": groups})
    j_idx = list(X.columns).index(test_var)
    R = np.zeros((1, 2 * p))
    R[0, j_idx] = 1.0
    R[0, p + j_idx] = -1.0
    w_cluster = fit_cluster.wald_test(R, scalar=True)

    # Joint stacked SUR Bartlett kernel HAC across months (lag=hac_lags)
    beta = fit_cluster.params
    resid = y_stack - X_stack @ beta
    e1, e2 = resid[:n], resid[n:]
    G = np.hstack([X_mat * e1[:, None], X_mat * e2[:, None]])  # [n, 2p]
    XtX_inv = np.linalg.inv(X_stack.T @ X_stack)
    Omega = G.T @ G
    for k in range(1, hac_lags + 1):
        w = 1.0 - k / (hac_lags + 1.0)
        Gk = G[k:].T @ G[:-k]
        Omega += w * (Gk + Gk.T)
    V_hac = XtX_inv @ Omega @ XtX_inv
    diff = float((R @ beta)[0])
    var_diff = max(float((R @ V_hac @ R.T)[0, 0]), 1e-16)
    chi2_hac = (diff ** 2) / var_diff
    p_hac = float(stats.chi2.sf(chi2_hac, df=1))

    b1 = float(beta[j_idx])
    b2 = float(beta[p + j_idx])
    return {
        "y1": y1_col,
        "y2": y2_col,
        "test_variable": test_var,
        "standardized": standardize_y,
        "n_paired_months": int(n),
        "beta_y1": round(b1, 5),
        "beta_y2": round(b2, 5),
        "diff_beta1_minus_beta2": round(diff, 5),
        "wald_chi2": round(chi2_hac, 4),
        "p_value": round(p_hac, 4),
        "wald_chi2_cluster_lag0": round(float(w_cluster.statistic), 4),
        "p_value_cluster_lag0": round(float(w_cluster.pvalue), 4),
        "cov_type": f"Joint Stacked SUR Bartlett-HAC (maxlags={hac_lags})",
        "reject_equality_5pct": bool(p_hac < 0.05),
    }


def run_h4_h5_coefficient_equality_tests(global_df: pd.DataFrame, hac_lags: int = 3) -> pd.DataFrame:
    """
    Formal Hypothesis H4 & H5 Coefficient-Equality Tests using Joint Stacked SUR Bartlett-HAC:
      - H4: Standardized GPR effect on Oil Realized Volatility vs Oil Price Level & Oil Returns
      - H5: GPR effect on Gold Returns vs Oil Returns (both raw % points and standardized SD units)
    """
    controls = [c for c in ("gpr_global", "vix", "dxy_ret_pct", "epu_us") if c in global_df.columns]
    tests = [
        ("H4_OilVol_vs_OilPrice_Std", _stacked_sur_wald_equality(global_df, "oil_rv_monthly", "oil_price", controls, standardize_y=True, hac_lags=hac_lags)),
        ("H4_OilVol_vs_OilRet_Std", _stacked_sur_wald_equality(global_df, "oil_rv_monthly", "oil_ret_pct", controls, standardize_y=True, hac_lags=hac_lags)),
        ("H5_GoldRet_vs_OilRet_Raw", _stacked_sur_wald_equality(global_df, "gold_ret_pct", "oil_ret_pct", controls, standardize_y=False, hac_lags=hac_lags)),
        ("H5_GoldRet_vs_OilRet_Std", _stacked_sur_wald_equality(global_df, "gold_ret_pct", "oil_ret_pct", controls, standardize_y=True, hac_lags=hac_lags)),
    ]
    rows = []
    for name, res in tests:
        res_copy = dict(res)
        res_copy["hypothesis_test"] = name
        rows.append(res_copy)
    return pd.DataFrame(rows)


def run_hac_lag_sensitivity_checks(
    global_df: pd.DataFrame,
    lags_list: tuple = (0, 1, 3, 4, 6),
) -> pd.DataFrame:
    """
    Compare Conventional OLS (lag=0) against Newey-West HAC at lags 1, 3, 4, and 6
    (with lag=4 matching Newey-West automatic plug-in rule floor(4*(T/100)^(2/9)) for T~200)
    across contemporaneous Gold/Oil returns and realized volatility models.
    """
    x_cols = [c for c in ("gpr_global", "vix", "dxy_ret_pct", "epu_us") if c in global_df.columns]
    rows = []
    for y_col in ("gold_ret_pct", "oil_ret_pct", "gold_rv_monthly", "oil_rv_monthly"):
        if y_col not in global_df.columns or not x_cols:
            continue
        sub = global_df[[y_col] + x_cols].replace([np.inf, -np.inf], np.nan).dropna()
        if len(sub) < 30:
            continue
        X = sm.add_constant(sub[x_cols].astype(float), has_constant="add")
        y = sub[y_col].astype(float)
        for L in lags_list:
            fit = sm.OLS(y, X).fit() if L == 0 else sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": int(L)})
            p_gpr = float(fit.pvalues["gpr_global"])
            rows.append({
                "dependent_var": y_col,
                "n_obs": int(fit.nobs),
                "cov_spec": "Conventional_OLS" if L == 0 else f"Newey-West_HAC_lag{L}",
                "hac_lags": int(L),
                "gpr_coef": round(float(fit.params["gpr_global"]), 6),
                "gpr_std_err": round(float(fit.bse["gpr_global"]), 6),
                "gpr_t_stat": round(float(fit.tvalues["gpr_global"]), 4),
                "gpr_p_value": round(p_gpr, 4),
                "significant_5pct": bool(p_gpr < 0.05),
                "r_squared": round(float(fit.rsquared), 4),
                "adj_r_squared": round(float(fit.rsquared_adj), 4),
            })
    return pd.DataFrame(rows)
