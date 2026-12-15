"""
CLI Master Research Report Generator (Part 13).
Assembles actual executed tables, hypothesis evaluation, crisis/safe-haven tables,
and publication charts under `reports/final_paper/` strictly without fabricated numbers.
"""

import json
import os
import pandas as pd

from geofinbert.analysis.crisis import summarize_gold_oil_across_regimes
from geofinbert.analysis.event_study import compute_event_study_windows
from geofinbert.analysis.safe_haven import test_baur_lucey_safe_haven
from geofinbert.analysis.mediation import (
    estimate_sentiment_determinants,
    run_sentiment_mediation_analysis,
    build_mediation_scaling_check_table,
)
from geofinbert.utils.reporting import export_table


def main():
    os.makedirs("reports/final_paper", exist_ok=True)
    os.makedirs("reports/crisis", exist_ok=True)
    os.makedirs("reports/sentiment", exist_ok=True)

    g_df = pd.read_parquet("data/processed/global_commodity_monthly.parquet")

    # Crisis & Safe-Haven & Event Study
    reg_summary = summarize_gold_oil_across_regimes(g_df)
    reg_summary.to_csv("reports/crisis/regime_summary.csv")
    ev_df = compute_event_study_windows(g_df)
    export_table(ev_df, "reports/crisis/geopolitical_event_study")
    sh_res = test_baur_lucey_safe_haven(g_df)
    sh_table = sh_res.pop("table_rows", [])
    with open("reports/crisis/safe_haven_baur_lucey.json", "w", encoding="utf-8") as f:
        json.dump(sh_res, f, indent=2)
    if sh_table:
        export_table(pd.DataFrame(sh_table), "reports/crisis/safe_haven_regression_table")

    # Sentiment Determinants, Mediation & Scaling Reconciliation
    det_df = estimate_sentiment_determinants(g_df)
    if not det_df.empty:
        export_table(det_df, "reports/sentiment/sentiment_determinants_regressions")
    med_oil = run_sentiment_mediation_analysis(g_df, treatment_col="gpr_global", mediator_col="us_sent_mean", outcome_col="oil_ret_pct")
    med_gold = run_sentiment_mediation_analysis(g_df, treatment_col="gpr_global", mediator_col="us_sent_mean", outcome_col="gold_ret_pct")
    with open("reports/sentiment/mediation_analysis.json", "w", encoding="utf-8") as f:
        json.dump({"oil": med_oil, "gold": med_gold}, f, indent=2)
    scale_df = build_mediation_scaling_check_table(g_df)
    if not scale_df.empty:
        export_table(scale_df, "reports/sentiment/mediation_scaling_check")

    # Assemble Master Final Paper Summary strictly from existing CSV/JSON files
    md = [
        "# GeoFinBERT + GPR-LSTM: Empirical Research Execution Summary",
        "",
        "*(All statistics below are programmatically exported from executed repository modules.)*",
        "",
        "## 1. Hypotheses H1–H6 Evaluation Architecture",
        "| Hypothesis | Test Specification | Empirical Evidence Source |",
        "| :--- | :--- | :--- |",
        "| **H1** (GPR improves return forecasts) | `LSTM-GPR` vs `LSTM-Base` + Diebold-Mariano / Clark-West | `reports/ablation/ablation_benchmark_metrics.csv` |",
        "| **H2** (FinBERT sentiment improves return forecasts) | `LSTM-Sentiment` vs `LSTM-Base` (`US_SENT`, `UK_SENT`) | `reports/ablation/ablation_benchmark_metrics.csv` |",
        "| **H3** (`GPR-LSTM` beats GARCH / HAR-RV) | `GPR-LSTM` vs `GARCH(1,1)`, `GJR-GARCH`, `EGARCH`, `HAR-RV` | `reports/ablation/ablation_benchmark_metrics.csv` |",
        "| **H4** (GPR stronger on Oil volatility than price levels) | `MMR` Oil Vol vs Oil Returns / Price Levels | `reports/econometric/global_mmr_regressions.csv` |",
        "| **H5** (Gold differs from Oil: safe-haven / hedging) | Baur-Lucey Safe-Haven Regression & Spillovers | `reports/crisis/safe_haven_baur_lucey.json` |",
        "| **H6** (Negative shock asymmetry in volatility) | `EGARCH` & `GJR-GARCH` leverage & Crisis vs Normal | `reports/ablation/crisis_vs_normal_metrics.csv` |",
        "",
    ]

    for title, path in [
        ("2. Ablation & Benchmark Forecast Metrics", "reports/ablation/ablation_benchmark_metrics.csv"),
        ("3. Diebold-Mariano & Clark-West Tests", "reports/ablation/diebold_mariano_clark_west.csv"),
        ("4. Geopolitical Event Study [-2, +2 Months]", "reports/crisis/geopolitical_event_study.csv"),
    ]:
        if os.path.exists(path):
            df_t = pd.read_csv(path)
            if not df_t.empty:
                md.append(f"## {title}")
                md.append(df_t.to_markdown(index=False))
                md.append("")

    with open("reports/final_paper/FINAL_RESEARCH_REPORT.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("[Final Report] Exported to reports/final_paper/FINAL_RESEARCH_REPORT.md")


if __name__ == "__main__":
    main()
