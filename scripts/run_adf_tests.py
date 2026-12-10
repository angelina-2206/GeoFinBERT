"""CLI Descriptive Statistics & Formal ADF / PP / KPSS Stationarity Suite (Part 6.1-6.2)."""

import os
import pandas as pd
from geofinbert.econometrics.descriptive import (
    compute_descriptive_table,
    compute_correlation_matrices,
    compute_country_macro_summary,
)
from geofinbert.econometrics.stationarity import run_full_stationarity_suite
from geofinbert.utils.reporting import export_table


def main():
    os.makedirs("reports/descriptive", exist_ok=True)
    os.makedirs("reports/econometric", exist_ok=True)

    g_df = pd.read_parquet("data/processed/global_commodity_monthly.parquet")
    c_df = pd.read_parquet("data/processed/country_panel_monthly.parquet")

    g_cols = [c for c in ("gold_price", "oil_price", "gold_ret_pct", "oil_ret_pct", "gold_rv_monthly", "oil_rv_monthly", "gpr_global", "gpr_us", "gpr_uk", "gprt", "gpra", "vix", "dxy_broad", "dxy_ret_pct", "epu_us", "us_sent_mean", "uk_sent_mean") if c in g_df.columns]
    desc_g = compute_descriptive_table(g_df, g_cols, group_name="Global_G_t")
    export_table(desc_g, "reports/descriptive/global_descriptive_stats")

    desc_c = compute_country_macro_summary(c_df)
    export_table(desc_c, "reports/descriptive/brics_country_descriptive_stats")

    corrs = compute_correlation_matrices(g_df, g_cols)
    corrs["pearson"].to_csv("reports/descriptive/global_pearson_corr.csv")
    corrs["spearman"].to_csv("reports/descriptive/global_spearman_corr.csv")

    adf_df = run_full_stationarity_suite(g_df, c_df, alpha=0.05)
    export_table(adf_df, "reports/econometric/adf_stationarity_results", sheet_name="Stationarity")
    print(f"[ADF Suite] Evaluated {len(adf_df)} variable-country series -> reports/econometric/adf_stationarity_results.csv")


if __name__ == "__main__":
    main()
