"""
Phase 2 Data Collection, Cleaning, Provenance Registry & Coverage Reporting.
Combines local primary/macro archives (primarayVardatan1.zip, macro_economicdata.zip)
with external FRED, OECD, ICE BofA, Caldara-Iacoviello, and Yahoo Finance sources.
"""

import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

from geofinbert.config import load_config
from geofinbert.data.archive_loader import (
    BRICS_PLUS_COUNTRIES,
    PRIMARY_FOCUS_COUNTRIES,
    load_commodity_prices_and_returns,
    load_gpr_datasets,
    load_macro_brics_and_global,
)
from geofinbert.data.external_collector import (
    fetch_fred_bundle,
    fetch_iacoviello_country_gpr,
    fetch_yahoo_daily_series,
)


def main():
    cfg = load_config("configs/data_config.yaml")
    paths = cfg["paths"]
    for k in ("interim_dir", "metadata_dir", "coverage_reports_dir", "raw_external_dir", "raw_primary_dir", "raw_macro_dir"):
        os.makedirs(paths[k], exist_ok=True)

    # Auto-extract zip archives if running in a fresh Colab clone where data/raw is empty
    if not os.path.exists(os.path.join(paths["raw_primary_dir"], "gpr_index.xlsx")) and os.path.exists("primarayVardatan1.zip"):
        with zipfile.ZipFile("primarayVardatan1.zip", "r") as zf:
            zf.extractall(paths["raw_primary_dir"])
    if not os.path.exists(os.path.join(paths["raw_macro_dir"], "BRICS_USD_Master_Flat.csv")) and os.path.exists("macro_economicdata.zip"):
        with zipfile.ZipFile("macro_economicdata.zip", "r") as zf:
            zf.extractall(paths["raw_macro_dir"])

    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    print("=" * 72)
    print("PHASE 2: DATA COLLECTION, VALIDATION & COVERAGE AUDIT")
    print("=" * 72)

    # 1. Load cleaned archive datasets
    print("\n[1/4] Loading & cleaning primary commodity and GPR archives...")
    comm_df = load_commodity_prices_and_returns(paths["raw_primary_dir"])
    country_gpr_df, gpr_ta_df = load_gpr_datasets(paths["raw_primary_dir"])

    print("[2/4] Loading & cleaning BRICS+ macro and global financial archives...")
    brics_macro_df, global_archive_df = load_macro_brics_and_global(
        paths["raw_macro_dir"],
        zero_as_missing_inflation=cfg["cleaning_rules"]["zero_as_missing_inflation"],
        zero_as_missing_epu=cfg["cleaning_rules"]["zero_as_missing_epu"],
    )

    comm_df.to_parquet(os.path.join(paths["interim_dir"], "commodities_monthly.parquet"), index=False)
    country_gpr_df.to_parquet(os.path.join(paths["interim_dir"], "gpr_brics_monthly.parquet"), index=False)
    gpr_ta_df.to_parquet(os.path.join(paths["interim_dir"], "gpr_global_ta_monthly.parquet"), index=False)
    brics_macro_df.to_parquet(os.path.join(paths["interim_dir"], "brics_macro_monthly.parquet"), index=False)
    global_archive_df.to_parquet(os.path.join(paths["interim_dir"], "global_macro_archive_monthly.parquet"), index=False)

    # 2. Fetch external authoritative series (FRED, Caldara-Iacoviello, Yahoo)
    print("\n[3/4] Collecting genuine external US, UK, Global VIX, Sovereign Risk & Daily Commodity series...")
    fred_dict, fred_registry = fetch_fred_bundle(cache_dir=paths["raw_external_dir"])
    iac_df, iac_meta = fetch_iacoviello_country_gpr(cache_dir=paths["raw_external_dir"])
    yahoo_dict, yahoo_registry = fetch_yahoo_daily_series(
        {"GC=F": "gold_daily_close", "CL=F": "wti_daily_close", "BZ=F": "brent_daily_close"},
        cache_dir=paths["raw_external_dir"],
    )

    # Save cleaned external monthly + daily tables
    daily_frames = []
    for sid in ("VIXCLS", "DTWEXBGS", "DCOILWTICO", "DCOILBRENTEU", "BAMLEMCBPIOAS", "BAMLH0A0HYM2"):
        if sid in fred_dict:
            daily_frames.append(fred_dict[sid].set_index("date"))
    for sym, df_y in yahoo_dict.items():
        daily_frames.append(df_y.set_index("date"))

    if daily_frames:
        daily_market = pd.concat(daily_frames, axis=1).sort_index().reset_index()
        daily_market = daily_market[
            (daily_market["date"] >= "2009-01-01") & (daily_market["date"] <= "2026-11-11")
        ]
        daily_market.to_parquet(os.path.join(paths["interim_dir"], "global_daily_market.parquet"), index=False)
        print(f" -> Saved daily market series: {daily_market.shape}")

    # Monthly US, UK, and BRICS sovereign yield series from FRED
    monthly_ext_frames = []
    for sid, df_s in fred_dict.items():
        var_name = [r["variable"] for r in fred_registry if r["dataset_id"] == f"FRED:{sid}"][0]
        tmp = df_s.copy()
        tmp["date"] = tmp["date"].dt.to_period("M").dt.to_timestamp()
        tmp_m = tmp.groupby("date", as_index=False)[var_name].mean().set_index("date")
        monthly_ext_frames.append(tmp_m)

    if monthly_ext_frames:
        ext_monthly = pd.concat(monthly_ext_frames, axis=1).sort_index().reset_index()
        # Causal US inflation YoY % from CPIAUCSL
        if "us_cpi_index" in ext_monthly.columns:
            ext_monthly["us_inflation_yoy"] = ext_monthly["us_cpi_index"].pct_change(12) * 100.0
        # UK FX as GBP per 1 USD (consistent with BRICS_USD_Master_Flat local currency per USD)
        if "uk_fx_usd_per_gbp" in ext_monthly.columns:
            ext_monthly["uk_fx_gbp_per_usd"] = 1.0 / ext_monthly["uk_fx_usd_per_gbp"].replace(0, np.nan)
        # Sovereign spreads over US 10Y Treasury benchmark
        if "us_10y_yield" in ext_monthly.columns:
            for c_col, spread_col in [
                ("uk_10y_yield", "uk_sov_spread_vs_us"),
                ("zaf_10y_yield", "zaf_sov_spread_vs_us"),
                ("ind_10y_yield", "ind_sov_spread_vs_us"),
                ("bra_10y_yield", "bra_sov_spread_vs_us"),
                ("rus_10y_yield", "rus_sov_spread_vs_us"),
                ("chn_10y_yield", "chn_sov_spread_vs_us"),
            ]:
                if c_col in ext_monthly.columns:
                    ext_monthly[spread_col] = ext_monthly[c_col] - ext_monthly["us_10y_yield"]
        ext_monthly.to_parquet(os.path.join(paths["interim_dir"], "external_macro_monthly.parquet"), index=False)
        print(f" -> Saved external monthly macro & sovereign spreads: {ext_monthly.shape}")

    if iac_df is not None:
        iac_df.to_parquet(os.path.join(paths["interim_dir"], "gpr_iacoviello_us_uk.parquet"), index=False)
        print(f" -> Saved Caldara-Iacoviello US/UK/Global GPR: {iac_df.shape}")

    # 3. Build Provenance Registry
    archive_registry = [
        {
            "variable": "gold_and_oil_prices_returns",
            "dataset_id": "primarayVardatan1/gold_and_oil_log_returns.xlsx",
            "source": "Author Primary Archive (BRICS+ & US/UK)",
            "url": "local:primarayVardatan1.zip",
            "retrieval_date": retrieved_at,
            "units": "USD/oz, USD/bbl, log return",
            "frequency": "monthly",
            "geographical_scope": "BRICS+ and US/UK",
            "country": "11 BRICS+ & US, UK",
            "transformation": "Cross-filled raw levels where log file had trailing Oil NaNs; computed causal 3/6/12M realized vol",
            "status": "validated",
            "valid_observations": str(len(comm_df)),
            "date_min": str(comm_df["date"].min().date()),
            "date_max": str(comm_df["date"].max().date()),
        },
        {
            "variable": "gpr_brics_and_ta",
            "dataset_id": "primarayVardatan1/gpr_index.xlsx",
            "source": "Author GPR Archive (Caldara-Iacoviello format)",
            "url": "local:primarayVardatan1.zip",
            "retrieval_date": retrieved_at,
            "units": "Index",
            "frequency": "monthly",
            "geographical_scope": "BRICS+ country & Global GPRT/GPRA",
            "country": "11 BRICS+ & Global",
            "transformation": "Reshaped long by country; stripped trailing empty Excel cols",
            "status": "validated",
            "valid_observations": str(len(country_gpr_df)),
            "date_min": str(country_gpr_df["date"].min().date()),
            "date_max": str(country_gpr_df["date"].max().date()),
        },
        {
            "variable": "brics_fx_usd",
            "dataset_id": "macro_economicdata/BRICS_USD_Master_Flat.csv",
            "source": "Author Macro Archive",
            "url": "local:macro_economicdata.zip",
            "retrieval_date": retrieved_at,
            "units": "Local currency per 1 USD",
            "frequency": "monthly",
            "geographical_scope": "BRICS+",
            "country": "11 BRICS+",
            "transformation": "Year-Month standardized; Iran_IRR gaps kept as NaN",
            "status": "validated",
            "valid_observations": str(int(brics_macro_df["fx_usd"].notna().sum())),
            "date_min": "2010-01-01",
            "date_max": "2026-08-01",
        },
        {
            "variable": "brics_interest_rates",
            "dataset_id": "macro_economicdata/BRICS_Interest_Rates_Grids_Jan2010_Aug2026.xlsx",
            "source": "Author Macro Archive",
            "url": "local:macro_economicdata.zip",
            "retrieval_date": retrieved_at,
            "units": "Percent per annum",
            "frequency": "monthly",
            "geographical_scope": "BRICS+",
            "country": "11 BRICS+",
            "transformation": "Exact country mapping; no nulls",
            "status": "validated",
            "valid_observations": str(int(brics_macro_df["interest_rate"].notna().sum())),
            "date_min": "2010-01-01",
            "date_max": "2026-08-01",
        },
        {
            "variable": "brics_inflation_yoy",
            "dataset_id": "macro_economicdata/infaltionrealnf.xlsx",
            "source": "Author Macro Archive",
            "url": "local:macro_economicdata.zip",
            "retrieval_date": retrieved_at,
            "units": "YoY % change",
            "frequency": "monthly",
            "geographical_scope": "BRICS+",
            "country": "11 BRICS+",
            "transformation": "Removed 2009 placeholder block; converted 0.0 missing blocks (e.g., RUS post-2022) to NaN",
            "status": "validated_with_gaps",
            "valid_observations": str(int(brics_macro_df["inflation_yoy"].notna().sum())),
            "date_min": "2010-01-01",
            "date_max": "2025-03-01",
        },
        {
            "variable": "global_epu_dxy_emv",
            "dataset_id": "macro_economicdata/{dxy,Global_Policy_Uncertainty_Data,e_vix}",
            "source": "Author Global Macro Archive",
            "url": "local:macro_economicdata.zip",
            "retrieval_date": retrieved_at,
            "units": "Index",
            "frequency": "monthly",
            "geographical_scope": "Global",
            "country": "Global",
            "transformation": "Stripped EPU citation row, converted 2026-08 EPU=0.0 to NaN, parsed dd-mm-yyyy EMV",
            "status": "validated",
            "valid_observations": str(len(global_archive_df)),
            "date_min": str(global_archive_df["date"].min().date()),
            "date_max": str(global_archive_df["date"].max().date()),
        },
    ]

    reg_df = pd.DataFrame(archive_registry + fred_registry + [iac_meta] + yahoo_registry)
    reg_df.to_csv(os.path.join(paths["metadata_dir"], "variable_registry.csv"), index=False)

    # 4. Generate Country-by-Country Data Coverage Report (11 BRICS+ + US & UK)
    print("\n[4/4] Generating country-level coverage & missingness reports...")
    panel_base = comm_df.merge(
        country_gpr_df, on=["date", "country"], how="left"
    ).merge(
        brics_macro_df, on=["date", "country"], how="left"
    )
    # Attach external US/UK/BRICS sovereign & US/UK macro counts cleanly for coverage matrix
    ext_m_path = os.path.join(paths["interim_dir"], "external_macro_monthly.parquet")
    ext_m = pd.read_parquet(ext_m_path) if os.path.exists(ext_m_path) else pd.DataFrame()
    if not ext_m.empty:
        # Map country-specific external series for US/UK/BRICS
        for idx, row in panel_base.iterrows():
            pass  # Vectorized mapping below
        ext_idx = ext_m.set_index("date")
        if "us_inflation_yoy" in ext_idx.columns:
            m_us = panel_base["country"] == "United States"
            panel_base.loc[m_us, "inflation_yoy"] = panel_base.loc[m_us, "date"].map(ext_idx["us_inflation_yoy"])
            panel_base.loc[m_us, "interest_rate"] = panel_base.loc[m_us, "date"].map(ext_idx.get("us_interest_rate", pd.Series(dtype=float)))
            panel_base.loc[m_us, "fx_usd"] = 1.0  # USD numeraire
            if "us_baa_10y_spread" in ext_idx.columns:
                panel_base.loc[m_us, "sovereign_risk_proxy"] = panel_base.loc[m_us, "date"].map(ext_idx["us_baa_10y_spread"])
            elif "us_hy_credit_oas" in ext_idx.columns:
                panel_base.loc[m_us, "sovereign_risk_proxy"] = panel_base.loc[m_us, "date"].map(ext_idx["us_hy_credit_oas"])
        if "uk_inflation_yoy" in ext_idx.columns:
            m_uk = panel_base["country"] == "United Kingdom"
            panel_base.loc[m_uk, "inflation_yoy"] = panel_base.loc[m_uk, "date"].map(ext_idx["uk_inflation_yoy"])
            panel_base.loc[m_uk, "interest_rate"] = panel_base.loc[m_uk, "date"].map(ext_idx.get("uk_interest_rate", pd.Series(dtype=float)))
            panel_base.loc[m_uk, "fx_usd"] = panel_base.loc[m_uk, "date"].map(ext_idx.get("uk_fx_gbp_per_usd", pd.Series(dtype=float)))
            if "uk_sov_spread_vs_us" in ext_idx.columns:
                panel_base.loc[m_uk, "sovereign_risk_proxy"] = panel_base.loc[m_uk, "date"].map(ext_idx["uk_sov_spread_vs_us"])
        for c_name, sp_col in [
            ("South Africa", "zaf_sov_spread_vs_us"),
            ("India", "ind_sov_spread_vs_us"),
            ("Brazil", "bra_sov_spread_vs_us"),
            ("Russia", "rus_sov_spread_vs_us"),
            ("China", "chn_sov_spread_vs_us"),
        ]:
            if sp_col in ext_idx.columns:
                mask = panel_base["country"] == c_name
                panel_base.loc[mask, "sovereign_risk_proxy"] = panel_base.loc[mask, "date"].map(ext_idx[sp_col])
    if "sovereign_risk_proxy" not in panel_base.columns:
        panel_base["sovereign_risk_proxy"] = np.nan

    if iac_df is not None:
        iac_idx = iac_df.set_index("date")
        if "GPRC_USA" in iac_idx.columns:
            m_us = panel_base["country"] == "United States"
            panel_base.loc[m_us, "country_gpr"] = panel_base.loc[m_us, "date"].map(iac_idx["GPRC_USA"])
        if "GPRC_GBR" in iac_idx.columns:
            m_uk = panel_base["country"] == "United Kingdom"
            panel_base.loc[m_uk, "country_gpr"] = panel_base.loc[m_uk, "date"].map(iac_idx["GPRC_GBR"])

    all_countries = PRIMARY_FOCUS_COUNTRIES + BRICS_PLUS_COUNTRIES
    cov_rows = []
    check_cols = ["Gold_USD_per_oz", "Oil_USD_per_barrel", "country_gpr", "inflation_yoy", "fx_usd", "interest_rate", "sovereign_risk_proxy"]
    for c in all_countries:
        sub = panel_base[(panel_base["country"] == c) & (panel_base["date"] <= "2026-08-01")]
        row_d = {
            "country": c,
            "layer": "Layer A (Primary)" if c in PRIMARY_FOCUS_COUNTRIES else "Layer B (BRICS+)",
            "rows_2010_2026_08": len(sub),
        }
        for col in check_cols:
            row_d[f"{col}_nonnull"] = int(sub[col].notna().sum())
            row_d[f"{col}_pct"] = round(float(sub[col].notna().mean() * 100), 1) if len(sub) > 0 else 0.0
        cov_rows.append(row_d)

    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(os.path.join(paths["coverage_reports_dir"], "country_coverage_matrix.csv"), index=False)

    # Write markdown report
    md = [
        "# Phase 2: 11 BRICS+ & US/UK Data Coverage Report",
        "",
        f"**Generated**: {retrieved_at}  ",
        "**Target Window**: `2010-01-01` to `2026-08-01` (200 Monthly Observations per Country)",
        "",
        "## 1. Country-Level Variable Coverage (% Non-Null across 200 Months)",
        "| Country | Layer | Gold | Oil | Country GPR | Inflation YoY | FX (vs USD) | Interest Rate | Sovereign Risk Proxy |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in cov_df.iterrows():
        md.append(
            f"| **{r['country']}** | {r['layer']} | {r['Gold_USD_per_oz_pct']}% | {r['Oil_USD_per_barrel_pct']}% | "
            f"{r['country_gpr_pct']}% | {r['inflation_yoy_pct']}% | {r['fx_usd_pct']}% | {r['interest_rate_pct']}% | {r['sovereign_risk_proxy_pct']}% |"
        )
    md.extend([
        "",
        "## 2. External Global & Macro Source Collection Status",
        "| Variable | Source ID | Status | Observations | Date Range |",
        "| :--- | :--- | :--- | :---: | :--- |",
    ])
    for _, r in reg_df.iterrows():
        md.append(f"| `{r['variable']}` | `{r['dataset_id']}` | {r['status']} | {r['valid_observations']} | {r['date_min']} -> {r['date_max']} |")

    report_path = os.path.join(paths["coverage_reports_dir"], "data_coverage_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"\nPhase 2 complete! Registry saved to {paths['metadata_dir']}/variable_registry.csv")
    print(f"Coverage report saved to {report_path}")


if __name__ == "__main__":
    main()
