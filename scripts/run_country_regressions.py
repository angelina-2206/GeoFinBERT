"""
CLI Econometric Pipeline (Part 6.3):
  - Country-wise OLS/HAC regressions for all 11 BRICS+ (Gold & Oil separately)
  - Global MMR, Oil->Gold spillover, Oil->GPR feedback
  - Panel FE/RE + Hausman test
  - Engle-Granger & Johansen cointegration + VARX/SVARX Granger/IRF/FEVD
  - Regression diagnostics (VIF, BG, BP, JB) & Robustness checks
"""

import json
import os
import pandas as pd

from geofinbert.econometrics.regression import (
    run_country_wise_regressions,
    run_global_mmr_and_spillover_regressions,
)
from geofinbert.econometrics.panel import run_panel_fe_re_hausman
from geofinbert.econometrics.cointegration import (
    test_engle_granger_and_johansen,
    estimate_varx_svarx_system,
)
from geofinbert.econometrics.diagnostics import run_regression_diagnostics
from geofinbert.econometrics.robustness import (
    run_econometric_robustness_checks,
    run_gold_gpr_structural_break_tests,
    run_h4_h5_coefficient_equality_tests,
    run_hac_lag_sensitivity_checks,
)
from geofinbert.utils.reporting import export_table


def main():
    os.makedirs("reports/econometric", exist_ok=True)
    g_df = pd.read_parquet("data/processed/global_commodity_monthly.parquet")
    c_df = pd.read_parquet("data/processed/country_panel_monthly.parquet")

    # 1. Country-wise regressions
    creg = run_country_wise_regressions(c_df, g_df, hac_lags=3)
    export_table(creg, "reports/econometric/country_wise_regressions", sheet_name="CountryOLS")

    # 2. Global MMR & Spillovers
    mmr = run_global_mmr_and_spillover_regressions(g_df, hac_lags=3)
    export_table(mmr, "reports/econometric/global_mmr_regressions", sheet_name="GlobalMMR")

    # 3. Panel FE / RE + Hausman across 11 BRICS+
    panel_feats = ["country_gpr", "inflation_yoy", "fx_log_change_pct", "interest_rate", "vix", "dxy_ret_pct", "epu_us"]
    p_gold = run_panel_fe_re_hausman(c_df, "gold_pct_return", panel_feats, spec_name="BRICS_Panel_Gold")
    p_oil = run_panel_fe_re_hausman(c_df, "oil_pct_return", panel_feats, spec_name="BRICS_Panel_Oil")
    panel_coefs = pd.concat([p_gold["coefficients"], p_oil["coefficients"]], ignore_index=True)
    export_table(panel_coefs, "reports/econometric/panel_fe_re_results", sheet_name="PanelResults")
    with open("reports/econometric/panel_hausman_tests.json", "w", encoding="utf-8") as f:
        json.dump([p_gold["hausman"], p_oil["hausman"]], f, indent=2)

    # 4. Cointegration (Bivariate vs 3-Var reconciliation) + VARX (Levels & Differenced GPR Robustness)
    coint_res = test_engle_granger_and_johansen(g_df, ["gold_price", "oil_price", "gpr_global"])
    endog_levels = [c for c in ("gpr_global", "oil_ret_pct", "gold_ret_pct", "us_sent_mean") if c in g_df.columns and g_df[c].notna().sum() >= 40]
    exog_c = [c for c in ("vix", "dxy_ret_pct", "epu_us") if c in g_df.columns]
    varx_res = estimate_varx_svarx_system(g_df, endog_cols=endog_levels, exog_cols=exog_c, spec_label="levels_gpr")

    # Robustness VARX with first-differenced d_gpr_global
    g_diff = g_df.copy()
    g_diff["d_gpr_global"] = g_diff["gpr_global"].diff()
    endog_diff = ["d_gpr_global" if c == "gpr_global" else c for c in endog_levels]
    varx_diff_res = estimate_varx_svarx_system(g_diff, endog_cols=endog_diff, exog_cols=exog_c, spec_label="diff_gpr_robustness")

    gc_frames = [
        f for f in (varx_res.get("granger_causality"), varx_diff_res.get("granger_causality"))
        if isinstance(f, pd.DataFrame) and not f.empty
    ]
    if gc_frames:
        export_table(pd.concat(gc_frames, ignore_index=True), "reports/econometric/varx_granger_causality")

    with open("reports/econometric/cointegration_and_varx_summary.json", "w", encoding="utf-8") as f:
        s_levels = {k: v for k, v in varx_res.items() if not isinstance(v, pd.DataFrame)}
        s_diff = {k: v for k, v in varx_diff_res.items() if not isinstance(v, pd.DataFrame)}
        json.dump({"cointegration": coint_res, "varx": s_levels, "varx_diff_robustness": s_diff}, f, indent=2)

    # 5. Residual Diagnostics (nlags=3 matching HAC), Lag Sensitivity (0,1,3,4,6), Structural Break & H4/H5 Equality
    diag_preds = ["gpr_global", "vix", "dxy_ret_pct", "epu_us"]
    diag_out = {
        "nlags": 3,
        "oil_ret_pct": run_regression_diagnostics(g_df, "oil_ret_pct", diag_preds, nlags=3),
        "gold_ret_pct": run_regression_diagnostics(g_df, "gold_ret_pct", diag_preds, nlags=3),
        "oil_rv_monthly": run_regression_diagnostics(g_df, "oil_rv_monthly", diag_preds, nlags=3),
        "gold_rv_monthly": run_regression_diagnostics(g_df, "gold_rv_monthly", diag_preds, nlags=3),
    }
    with open("reports/econometric/diagnostics_summary.json", "w", encoding="utf-8") as f:
        json.dump(diag_out, f, indent=2)

    hac_sens = run_hac_lag_sensitivity_checks(g_df)
    export_table(hac_sens, "reports/econometric/hac_lag_sensitivity")

    rob_oil = run_econometric_robustness_checks(g_df, y_col="oil_ret_pct")
    rob_gold = run_econometric_robustness_checks(g_df, y_col="gold_ret_pct")
    export_table(pd.concat([rob_oil, rob_gold], ignore_index=True), "reports/econometric/robustness_checks")

    sb_res = run_gold_gpr_structural_break_tests(g_df)
    if isinstance(sb_res.get("chow_tests"), pd.DataFrame) and not sb_res["chow_tests"].empty:
        export_table(sb_res["chow_tests"], "reports/econometric/structural_break_tests")
    with open("reports/econometric/structural_break_supf.json", "w", encoding="utf-8") as f:
        json.dump(sb_res.get("quandt_sup_f", {}), f, indent=2)

    h45_df = run_h4_h5_coefficient_equality_tests(g_df, hac_lags=3)
    export_table(h45_df, "reports/econometric/hypothesis_h4_h5_equality_tests")
    print("[Econometrics] Completed country regressions (HAC), panel FE/RE, cointegration reconciliation, VARX levels/diff, diagnostics/lag-sensitivity, Chow breaks & H4/H5 SUR-HAC tests.")


if __name__ == "__main__":
    main()
