"""
Sentiment Determinants & Two-Step Mediation Pipeline (Draft.pdf Sec 4.2 & Part 7.3).
Upgrades all mediation regressions to Newey-West HAC SEs and provides an explicit
scaling diagnostic reconciling mediation path `a` vs determinant regressions across
raw GPR index levels (`gpr_global` vs `gpr_us`) and 1-SD standardized effects.
"""

from typing import Any, Dict, List
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from geofinbert.econometrics.regression import fit_hac_ols


def estimate_sentiment_determinants(global_df: pd.DataFrame, hac_lags: int = 3) -> pd.DataFrame:
    """
    Estimate separate HAC determinant models for US_SENT and UK_SENT against GPR, GPRT, GPRA,
    VIX, DXY_RET, EPU, Gold/Oil returns, and news article volume (Part 7.3).
    """
    df = global_df.sort_values("date").copy()
    tables = []
    controls = ["vix", "dxy_ret_pct", "epu_us", "gold_ret_pct", "oil_ret_pct"]
    for sent_col, gpr_pref, vol_col in [
        ("us_sent_mean", "gpr_us", "us_article_count"),
        ("uk_sent_mean", "gpr_uk", "uk_article_count"),
    ]:
        if sent_col not in df.columns or df[sent_col].notna().sum() < 15:
            continue
        for gpr_var in [c for c in ("gpr_global", gpr_pref, "gprt", "gpra") if c in df.columns]:
            preds = [gpr_var] + [c for c in controls + [vol_col] if c in df.columns]
            t = fit_hac_ols(df, sent_col, preds, spec_name=f"Det_{sent_col}_{gpr_var}", country="US_UK", hac_lags=hac_lags, min_obs=15)
            if not t.empty:
                tables.append(t)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def run_sentiment_mediation_analysis(
    global_df: pd.DataFrame,
    treatment_col: str = "gpr_global",
    mediator_col: str = "us_sent_mean",
    outcome_col: str = "oil_ret_pct",
    control_cols: List[str] = None,
    n_boot: int = 500,
    hac_lags: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Two-step HAC mediation test (Draft.pdf Sec 4.2):
      Step 1 (a path): M_t = i1 + a * X_t + Gamma1 * Controls_t + e1
      Step 2 (b & c'): Y_t = i2 + c' * X_t + b * M_t + Gamma2 * Controls_t + e2
    Reports both raw slope and 1-SD standardized GPR effect (`a_per_1sd_gpr`) for clear scaling reconciliation.
    """
    ctrls = list(
        dict.fromkeys(
            c
            for c in (control_cols or ["vix", "dxy_ret_pct", "epu_us"])
            if c in global_df.columns and c not in {treatment_col, mediator_col, outcome_col}
        )
    )
    cols = list(dict.fromkeys([treatment_col, mediator_col, outcome_col] + ctrls))
    if any(c not in global_df.columns for c in (treatment_col, mediator_col, outcome_col)):
        return {"status": "Missing columns for mediation"}

    sub = global_df[cols].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    if len(sub) < 20:
        return {"status": "Insufficient observations", "n_obs": int(len(sub))}

    # Drop zero-variance controls cleanly so OLS + HAC stays full-rank
    ctrls = [c for c in ctrls if float(sub[c].std(ddof=1)) > 1e-12]

    gpr_mean = float(sub[treatment_col].mean())
    gpr_std = float(sub[treatment_col].std(ddof=1))

    y_m = sub[mediator_col].astype(float).squeeze()
    X_m = sm.add_constant(sub[[treatment_col] + ctrls].astype(float), has_constant="add")
    fit_m = sm.OLS(y_m, X_m).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    a = float(fit_m.params[treatment_col])
    se_a = float(fit_m.bse[treatment_col])

    y_out = sub[outcome_col].astype(float).squeeze()
    X_y = sm.add_constant(sub[[treatment_col, mediator_col] + ctrls].astype(float), has_constant="add")
    fit_y = sm.OLS(y_out, X_y).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    b = float(fit_y.params[mediator_col])
    se_b = float(fit_y.bse[mediator_col])
    c_prime = float(fit_y.params[treatment_col])

    indirect = a * b
    sobel_se = float(np.sqrt(max((b ** 2) * (se_a ** 2) + (a ** 2) * (se_b ** 2), 1e-16)))
    sobel_z = indirect / sobel_se
    sobel_p = float(2.0 * stats.norm.sf(abs(sobel_z)))

    rng = np.random.default_rng(seed)
    boot_ind = []
    n = len(sub)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sb = sub.iloc[idx]
        fm = sm.OLS(sb[mediator_col].values, sm.add_constant(sb[[treatment_col] + ctrls].values, has_constant="add")).fit()
        fy = sm.OLS(sb[outcome_col].values, sm.add_constant(sb[[treatment_col, mediator_col] + ctrls].values, has_constant="add")).fit()
        boot_ind.append(float(fm.params[1] * fy.params[2]))

    ci_lo, ci_hi = np.percentile(boot_ind, [2.5, 97.5])
    return {
        "treatment": treatment_col,
        "treatment_mean": round(gpr_mean, 4),
        "treatment_std": round(gpr_std, 4),
        "mediator": mediator_col,
        "outcome": outcome_col,
        "controls": ctrls,
        "cov_type": f"Newey-West HAC (maxlags={hac_lags})",
        "n_obs": int(n),
        "path_a_raw": round(a, 6),
        "path_a_per_1sd_gpr": round(a * gpr_std, 6),
        "path_a_hac_pvalue": round(float(fit_m.pvalues[treatment_col]), 4),
        "path_b_sent_to_outcome": round(b, 6),
        "path_b_hac_pvalue": round(float(fit_y.pvalues[mediator_col]), 4),
        "direct_effect_c_prime": round(c_prime, 6),
        "indirect_effect_ab_raw": round(indirect, 6),
        "indirect_effect_per_1sd_gpr": round(indirect * gpr_std, 6),
        "sobel_z": round(float(sobel_z), 4),
        "sobel_p_value": round(sobel_p, 4),
        "bootstrap_ci_95": [round(float(ci_lo), 6), round(float(ci_hi), 6)],
        "mediation_significant": bool((ci_lo > 0) or (ci_hi < 0)),
    }


def build_mediation_scaling_check_table(global_df: pd.DataFrame, hac_lags: int = 3) -> pd.DataFrame:
    """
    Reconcile path-a differences across GPR specifications (gpr_global vs gpr_us)
    and control sets (Mediation baseline controls, cross-asset controls, and exact Table 12 determinant model).
    """
    rows = []
    med_ctrls = ["vix", "dxy_ret_pct", "epu_us"]
    det_ctrls = ["vix", "dxy_ret_pct", "epu_us", "gold_ret_pct", "oil_ret_pct", "us_article_count"]
    for outcome in ("oil_ret_pct", "gold_ret_pct"):
        ext_med_ctrls = [c for c in det_ctrls if c != outcome]
        for gpr_col in ("gpr_global", "gpr_us"):
            if gpr_col not in global_df.columns:
                continue
            for label, ctrls in [("Mediation_Base_Controls", med_ctrls), ("Mediation_Extended_Controls", ext_med_ctrls)]:
                res = run_sentiment_mediation_analysis(
                    global_df, treatment_col=gpr_col, mediator_col="us_sent_mean",
                    outcome_col=outcome, control_cols=ctrls, n_boot=200, hac_lags=hac_lags,
                )
                if "path_a_raw" in res:
                    rows.append({
                        "outcome": outcome,
                        "gpr_variable": gpr_col,
                        "control_spec": label,
                        "n_obs": res["n_obs"],
                        "gpr_mean": res["treatment_mean"],
                        "gpr_std": res["treatment_std"],
                        "path_a_raw": res["path_a_raw"],
                        "path_a_per_1sd_gpr": res["path_a_per_1sd_gpr"],
                        "path_a_hac_pvalue": res["path_a_hac_pvalue"],
                        "path_b_sent_to_outcome": res["path_b_sent_to_outcome"],
                        "indirect_ab_raw": res["indirect_effect_ab_raw"],
                    })

    # Exact Table 12 Sentiment Determinant specification (both gold & oil returns + article volume in RHS)
    for gpr_col in ("gpr_global", "gpr_us"):
        if gpr_col not in global_df.columns or "us_sent_mean" not in global_df.columns:
            continue
        preds = [gpr_col] + [c for c in det_ctrls if c in global_df.columns]
        t_det = fit_hac_ols(global_df, "us_sent_mean", preds, spec_name=f"DetExact_{gpr_col}", country="US_UK", hac_lags=hac_lags, min_obs=15)
        if not t_det.empty:
            row_gpr = t_det[t_det["variable"] == gpr_col]
            if not row_gpr.empty:
                r = row_gpr.iloc[0]
                sub_cols = list(dict.fromkeys(["us_sent_mean"] + preds))
                sub_clean = global_df[sub_cols].replace([np.inf, -np.inf], np.nan).dropna()
                g_mean = float(sub_clean[gpr_col].mean()) if len(sub_clean) else np.nan
                g_std = float(sub_clean[gpr_col].std(ddof=1)) if len(sub_clean) > 1 else np.nan
                a_raw = float(r["coef"])
                rows.append({
                    "outcome": "us_sent_mean_determinants_only",
                    "gpr_variable": gpr_col,
                    "control_spec": "Determinants_Table12_Exact",
                    "n_obs": int(r["n_obs"]),
                    "gpr_mean": round(g_mean, 4) if pd.notna(g_mean) else np.nan,
                    "gpr_std": round(g_std, 4) if pd.notna(g_std) else np.nan,
                    "path_a_raw": round(a_raw, 6),
                    "path_a_per_1sd_gpr": round(a_raw * g_std, 6) if pd.notna(g_std) else np.nan,
                    "path_a_hac_pvalue": round(float(r["p_value"]), 4),
                    "path_b_sent_to_outcome": np.nan,
                    "indirect_ab_raw": np.nan,
                })
    return pd.DataFrame(rows)
