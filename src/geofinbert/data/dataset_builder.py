"""
Integrated Dataset Builder (Draft.pdf Section 5.6.1 & Part 5).
Produces the two complementary strictly separated research structures:
  A. Country-level Analytical Dataset D_{i,t} (`data/processed/country_panel_monthly.parquet` & .csv)
     Covers the 11 BRICS+ economies without fabricating or silently duplicating global targets as
     11 independent commodity markets.
  B. Global Commodity & Sentiment Dataset G_t (`data/processed/global_commodity_monthly.parquet` & .csv)
     Non-duplicated international Gold/Oil benchmarks, VIXCLS, Fed Broad DXY + DXYRET, US EPU,
     Global GPR / GPRT / GPRA, US_SENT, and UK_SENT.
Also delegates to existing `unified_builder.py` for full backwards compatibility.
"""

import os
from typing import Tuple
import numpy as np
import pandas as pd

from geofinbert.data.archive_loader import BRICS_PLUS_COUNTRIES
from geofinbert.data.preprocessing import (
    compute_pct_log_return,
    compute_realized_volatility_from_returns,
    transform_country_panel_variables,
)
from geofinbert.data.alignment import compute_monthly_realized_vol_from_daily
from geofinbert.data.validation import (
    audit_repeated_commodity_benchmarks,
    detect_outliers_iqr_and_zscore,
    generate_coverage_reports,
)
from geofinbert.data.unified_builder import (
    build_unified_monthly_datasets,
    build_unified_daily_dataset,
)


def build_draft_compliant_datasets(
    interim_dir: str = "data/interim",
    processed_dir: str = "data/processed",
    reports_dir: str = "reports/data_coverage",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build the exact D_{i,t} (Country-level 11 BRICS+ panel) and G_t (Global commodity & US/UK sentiment)
    datasets defined in Draft.pdf Section 5.6.1, using percentage log returns (100 * dln P).
    """
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    comm = pd.read_parquet(os.path.join(interim_dir, "commodities_monthly.parquet"))
    gpr_brics = pd.read_parquet(os.path.join(interim_dir, "gpr_brics_monthly.parquet"))
    gpr_ta = pd.read_parquet(os.path.join(interim_dir, "gpr_global_ta_monthly.parquet"))
    brics_macro = pd.read_parquet(os.path.join(interim_dir, "brics_macro_monthly.parquet"))
    global_arch = pd.read_parquet(os.path.join(interim_dir, "global_macro_archive_monthly.parquet"))

    ext_path = os.path.join(interim_dir, "external_macro_monthly.parquet")
    ext_m = pd.read_parquet(ext_path) if os.path.exists(ext_path) else pd.DataFrame()
    iac_path = os.path.join(interim_dir, "gpr_iacoviello_us_uk.parquet")
    iac_df = pd.read_parquet(iac_path) if os.path.exists(iac_path) else pd.DataFrame()
    daily_path = os.path.join(interim_dir, "global_daily_market.parquet")
    daily_df = pd.read_parquet(daily_path) if os.path.exists(daily_path) else pd.DataFrame()

    # Check both new sentiment dir & legacy interim path
    sent_path = "data/sentiment/monthly_sentiment_features.parquet"
    if not os.path.exists(sent_path):
        sent_path = os.path.join(interim_dir, "sentiment_features_monthly.parquet")
    sent_m = pd.read_parquet(sent_path) if os.path.exists(sent_path) else pd.DataFrame()

    # 1. Construct Global Dataset G_t (authoritative international benchmark = US series from US&UK sheet + FRED)
    us_comm = comm[comm["country"] == "United States"][["date", "Gold_USD_per_oz", "Oil_USD_per_barrel"]].copy()
    us_comm = us_comm.rename(columns={"Gold_USD_per_oz": "gold_price", "Oil_USD_per_barrel": "oil_price"})
    us_comm = us_comm.sort_values("date").reset_index(drop=True)

    # Supplement missing trailing 2026-06..08 Oil USD/bbl ONLY from FRED WTI/Brent monthly mean if needed?
    # Keep strictly documented without mixing benchmark definitions, or add explicit FRED WTI & Brent columns
    us_comm["gold_ret_pct"] = compute_pct_log_return(us_comm["gold_price"])
    us_comm["oil_ret_pct"] = compute_pct_log_return(us_comm["oil_price"])
    us_comm["gold_vol_3m"] = compute_realized_volatility_from_returns(us_comm["gold_ret_pct"], 3)
    us_comm["oil_vol_3m"] = compute_realized_volatility_from_returns(us_comm["oil_ret_pct"], 3)

    # Compute true monthly Realized Volatility from daily GC=F and CL=F (Draft.pdf Sec 4.4 RV_t)
    g_df = us_comm.merge(gpr_ta, on="date", how="outer").merge(global_arch, on="date", how="left")
    if not daily_df.empty:
        if "gold_daily_close" in daily_df.columns:
            rv_g = compute_monthly_realized_vol_from_daily(daily_df, "gold_daily_close", out_col="gold_rv_monthly")
            g_df = g_df.merge(rv_g, on="date", how="left")
        oil_d_col = "wti_daily_close" if "wti_daily_close" in daily_df.columns else "wti_oil_daily"
        if oil_d_col in daily_df.columns:
            rv_o = compute_monthly_realized_vol_from_daily(daily_df, oil_d_col, out_col="oil_rv_monthly")
            g_df = g_df.merge(rv_o, on="date", how="left")

    if not ext_m.empty:
        keep_ext = [c for c in ("date", "vix_cboe", "dxy_broad_fred", "us_epu", "uk_epu", "us_10y_yield", "us_baa_10y_spread", "us_inflation_yoy", "us_interest_rate", "uk_inflation_yoy", "uk_interest_rate", "uk_fx_gbp_per_usd", "uk_sov_spread_vs_us") if c in ext_m.columns]
        g_df = g_df.merge(ext_m[keep_ext], on="date", how="left")
        if "dxy_broad_fred" in g_df.columns:
            g_df["dxy_ret_pct"] = compute_pct_log_return(g_df["dxy_broad_fred"])
    if not iac_df.empty:
        g_df = g_df.merge(
            iac_df.rename(columns={"GPR": "gpr_global", "GPRC_USA": "gpr_us", "GPRC_GBR": "gpr_uk"})[
                [c for c in ("date", "gpr_global", "gpr_us", "gpr_uk") if c in ("date", "GPR", "GPRC_USA", "GPRC_GBR") or c in ("date", "gpr_global", "gpr_us", "gpr_uk")]
            ],
            on="date",
            how="left",
        )
        # Ensure clean column rename in case rename happened inline
    if "GPR" in g_df.columns:
        g_df = g_df.rename(columns={"GPR": "gpr_global", "GPRC_USA": "gpr_us", "GPRC_GBR": "gpr_uk"})
    if "gpr_global" not in g_df.columns:
        g_df["gpr_global"] = g_df.get("gpr_global_proxy", np.nan)

    # Set authoritative VIX, DXY, EPU aliases matching Draft.pdf Section 5.2.4
    g_df["vix"] = g_df["vix_cboe"] if "vix_cboe" in g_df.columns else g_df.get("emv_overall")
    g_df["dxy_broad"] = g_df["dxy_broad_fred"] if "dxy_broad_fred" in g_df.columns else g_df.get("dxy")
    if "dxy_ret_pct" not in g_df.columns and "dxy_broad" in g_df.columns:
        g_df["dxy_ret_pct"] = compute_pct_log_return(g_df["dxy_broad"])
    g_df["epu_us"] = g_df["us_epu"] if "us_epu" in g_df.columns else g_df.get("gepu_current")

    if not sent_m.empty:
        g_df = g_df.merge(sent_m, on="date", how="left")

    g_df = g_df[(g_df["date"] >= "2010-01-01") & (g_df["date"] <= "2026-08-01")].sort_values("date").reset_index(drop=True)
    # Forward 1-month forecasting targets
    g_df["target_gold_ret_next"] = g_df["gold_ret_pct"].shift(-1)
    g_df["target_oil_ret_next"] = g_df["oil_ret_pct"].shift(-1)
    g_df["target_gold_rv_next"] = g_df["gold_rv_monthly"].shift(-1) if "gold_rv_monthly" in g_df.columns else g_df["gold_vol_3m"].shift(-1)
    g_df["target_oil_rv_next"] = g_df["oil_rv_monthly"].shift(-1) if "oil_rv_monthly" in g_df.columns else g_df["oil_vol_3m"].shift(-1)
    g_df["target_gold_price_next"] = g_df["gold_price"].shift(-1)
    g_df["target_oil_price_next"] = g_df["oil_price"].shift(-1)

    g_out = os.path.join(processed_dir, "global_commodity_monthly.parquet")
    g_df.to_parquet(g_out, index=False)
    g_df.to_csv(g_out.replace(".parquet", ".csv"), index=False, encoding="utf-8")

    # 2. Construct Country-Level Dataset D_{i,t} (11 BRICS+)
    c_df = comm[comm["country"].isin(BRICS_PLUS_COUNTRIES)].merge(
        gpr_brics, on=["date", "country"], how="left"
    ).merge(
        brics_macro, on=["date", "country"], how="left"
    )
    c_df = transform_country_panel_variables(c_df)
    c_df["sovereign_risk_spread"] = np.nan
    if not ext_m.empty:
        ext_idx = ext_m.set_index("date")
        for cname, sp in [
            ("South Africa", "zaf_sov_spread_vs_us"),
            ("India", "ind_sov_spread_vs_us"),
            ("Brazil", "bra_sov_spread_vs_us"),
            ("Russia", "rus_sov_spread_vs_us"),
            ("China", "chn_sov_spread_vs_us"),
        ]:
            if sp in ext_idx.columns:
                mask = c_df["country"] == cname
                c_df.loc[mask, "sovereign_risk_spread"] = c_df.loc[mask, "date"].map(ext_idx[sp])

    # Merge global context columns cleanly flagged
    global_ctx_cols = [c for c in ("date", "gold_ret_pct", "oil_ret_pct", "gold_rv_monthly", "oil_rv_monthly", "gpr_global", "gprt", "gpra", "vix", "dxy_broad", "dxy_ret_pct", "epu_us") if c in g_df.columns]
    c_df = c_df.merge(
        g_df[global_ctx_cols].rename(columns={"gold_ret_pct": "global_gold_ret_pct", "oil_ret_pct": "global_oil_ret_pct"}),
        on="date",
        how="left",
    )
    c_df = c_df[(c_df["date"] >= "2010-01-01") & (c_df["date"] <= "2026-08-01")].sort_values(["country", "date"]).reset_index(drop=True)

    c_out = os.path.join(processed_dir, "country_panel_monthly.parquet")
    c_df.to_parquet(c_out, index=False)
    c_df.to_csv(c_out.replace(".parquet", ".csv"), index=False, encoding="utf-8")

    # 3. Run validation audits & save reports
    bench_audit = audit_repeated_commodity_benchmarks(comm)
    outliers_df = detect_outliers_iqr_and_zscore(
        g_df, [c for c in ("gold_ret_pct", "oil_ret_pct", "vix", "gpr_global", "gprt", "gpra") if c in g_df.columns]
    )
    generate_coverage_reports(c_df, g_df, bench_audit, outliers_df, out_dir=reports_dir)

    # Also keep unified builders synced cleanly
    build_unified_monthly_datasets(interim_dir=interim_dir, processed_dir=processed_dir, reports_dir=reports_dir)
    build_unified_daily_dataset(interim_dir=interim_dir, processed_dir=processed_dir)
    return c_df, g_df
