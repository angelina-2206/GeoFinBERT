"""
Phase 5 & 6 Unified Research Dataset Builder.

Integrates Commodity Prices/Returns/Volatility, Geopolitical Risk (GPR/GPRT/GPRA + Country GPR),
Country Macroeconomic Variables, Global Financial Indicators (VIX, DXY, EPU),
and GeoFinBERT Sentiment Streams (US, UK, BRICS+, Global) into reproducible,
chronologically aligned, leak-free research datasets:
  1. `unified_us_uk_monthly.parquet` (Layer A Primary Focus: US & UK + Global Commodities)
  2. `unified_brics_panel_monthly.parquet` (Layer B International Panel: 11 BRICS+ Countries)
  3. `unified_us_uk_daily.parquet` (High-frequency daily Gold, Oil, VIX, DXY + Daily US/UK Sentiment)
"""

import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from geofinbert.data.archive_loader import BRICS_PLUS_COUNTRIES, PRIMARY_FOCUS_COUNTRIES


def compute_realized_vol_series(log_ret: pd.Series, window: int) -> pd.Series:
    """Causal rolling realized volatility (unannualized std of log returns)."""
    return log_ret.rolling(window=window, min_periods=max(2, window // 2)).std()


def build_unified_monthly_datasets(
    interim_dir: str = "data/interim",
    processed_dir: str = "data/processed",
    reports_dir: str = "reports/data_coverage",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Assemble the monthly US/UK primary dataset and the 11-country BRICS+ panel
    without fabricating values or backward-filling future observations.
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

    sent_path = os.path.join(interim_dir, "sentiment_features_monthly.parquet")
    sent_m = pd.read_parquet(sent_path) if os.path.exists(sent_path) else pd.DataFrame()

    # Build Global Layer C monthly table (strictly tagged with global_ prefix where distinct)
    global_df = gpr_ta.merge(global_arch, on="date", how="outer").sort_values("date")
    if not ext_m.empty:
        ext_cols = ["date"] + [
            c for c in (
                "vix_cboe", "dxy_broad_fred", "us_epu", "uk_epu", "us_10y_yield",
                "em_sovereign_corp_oas", "us_baa_10y_spread", "us_hy_credit_oas",
                "us_inflation_yoy", "us_interest_rate", "uk_inflation_yoy",
                "uk_interest_rate", "uk_fx_gbp_per_usd", "uk_sov_spread_vs_us",
                "zaf_sov_spread_vs_us", "ind_sov_spread_vs_us",
                "bra_sov_spread_vs_us", "rus_sov_spread_vs_us", "chn_sov_spread_vs_us",
            )
            if c in ext_m.columns
        ]
        global_df = global_df.merge(ext_m[ext_cols], on="date", how="left")

    if not iac_df.empty:
        iac_renamed = iac_df.rename(columns={
            "GPR": "gpr_global",
            "GPRT": "gprt_global_iac",
            "GPRA": "gpra_global_iac",
            "GPRC_USA": "gpr_us",
            "GPRC_GBR": "gpr_uk",
        })
        global_df = global_df.merge(iac_renamed, on="date", how="left")
    else:
        global_df["gpr_global"] = global_df["gpr_global_proxy"]

    # ------------------------------------------------------------------
    # 1. Layer A: Unified US & UK Monthly Research Dataset (2010-01..2026-08)
    # ------------------------------------------------------------------
    us_comm = comm[comm["country"] == "United States"].drop(columns=["country", "geo_group"]).rename(
        columns={
            "Gold_USD_per_oz": "gold_price_us",
            "Oil_USD_per_barrel": "oil_price_us",
            "Gold_Log_Return": "gold_return_us",
            "Oil_Log_Return": "oil_return_us",
            "Gold_Vol_3m": "gold_vol_3m_us",
            "Oil_Vol_3m": "oil_vol_3m_us",
            "Gold_Vol_6m": "gold_vol_6m_us",
            "Oil_Vol_6m": "oil_vol_6m_us",
            "Gold_Vol_12m": "gold_vol_12m_us",
            "Oil_Vol_12m": "oil_vol_12m_us",
        }
    )
    uk_comm = comm[comm["country"] == "United Kingdom"].drop(columns=["country", "geo_group"]).rename(
        columns={
            "Gold_USD_per_oz": "gold_price_uk",
            "Oil_USD_per_barrel": "oil_price_uk",
            "Gold_Log_Return": "gold_return_uk",
            "Oil_Log_Return": "oil_return_uk",
            "Gold_Vol_3m": "gold_vol_3m_uk",
            "Oil_Vol_3m": "oil_vol_3m_uk",
        }
    )[["date", "gold_price_uk", "oil_price_uk", "gold_return_uk", "oil_return_uk", "gold_vol_3m_uk", "oil_vol_3m_uk"]]

    us_uk_df = us_comm.merge(uk_comm, on="date", how="outer").merge(global_df, on="date", how="left")
    if not sent_m.empty:
        us_uk_df = us_uk_df.merge(sent_m, on="date", how="left")

    us_uk_df = us_uk_df[(us_uk_df["date"] >= "2010-01-01") & (us_uk_df["date"] <= "2026-08-01")].sort_values("date").reset_index(drop=True)

    # Canonical target aliases & strictly causal next-period (t+1) forecast targets
    us_uk_df["gold_return"] = us_uk_df["gold_return_us"]
    us_uk_df["oil_return"] = us_uk_df["oil_return_us"]
    us_uk_df["gold_realized_vol"] = us_uk_df["gold_vol_3m_us"]
    us_uk_df["oil_realized_vol"] = us_uk_df["oil_vol_3m_us"]
    # Forward 1-step targets (row t holds predictors lagged <= t and predicts t+1 outcome cleanly)
    us_uk_df["target_gold_return_next"] = us_uk_df["gold_return"].shift(-1)
    us_uk_df["target_oil_return_next"] = us_uk_df["oil_return"].shift(-1)
    us_uk_df["target_gold_vol_next"] = us_uk_df["gold_realized_vol"].shift(-1)
    us_uk_df["target_oil_vol_next"] = us_uk_df["oil_realized_vol"].shift(-1)

    us_uk_out = os.path.join(processed_dir, "unified_us_uk_monthly.parquet")
    us_uk_df.to_parquet(us_uk_out, index=False)
    us_uk_df.to_csv(us_uk_out.replace(".parquet", ".csv"), index=False, encoding="utf-8")

    # ------------------------------------------------------------------
    # 2. Layer B: Unified 11-Country BRICS+ Panel Dataset
    # ------------------------------------------------------------------
    brics_df = comm[comm["country"].isin(BRICS_PLUS_COUNTRIES)].merge(
        gpr_brics, on=["date", "country"], how="left"
    ).merge(
        brics_macro, on=["date", "country"], how="left"
    )

    # Attach global Layer C variables cleanly marked as global context
    global_cols_for_panel = [
        c for c in ("date", "gpr_global", "gprt", "gpra", "dxy", "gepu_current", "gepu_ppp", "emv_overall", "vix_cboe", "us_epu", "uk_epu")
        if c in global_df.columns
    ]
    brics_df = brics_df.merge(global_df[global_cols_for_panel], on="date", how="left")

    # Attach available country sovereign spreads without cross-country fabrication
    brics_df["sovereign_risk_spread"] = np.nan
    spread_country_map = {
        "South Africa": "zaf_sov_spread_vs_us",
        "India": "ind_sov_spread_vs_us",
        "Brazil": "bra_sov_spread_vs_us",
        "Russia": "rus_sov_spread_vs_us",
        "China": "chn_sov_spread_vs_us",
    }
    if not ext_m.empty:
        ext_idx = ext_m.set_index("date")
        for c_name, sp_col in spread_country_map.items():
            if sp_col in ext_idx.columns:
                mask = brics_df["country"] == c_name
                brics_df.loc[mask, "sovereign_risk_spread"] = brics_df.loc[mask, "date"].map(ext_idx[sp_col])

    if not sent_m.empty:
        sent_cols = [c for c in sent_m.columns if c.startswith(("us_sent", "uk_sent", "brics_sent", "all_sent", "us_no_news", "uk_no_news", "brics_no_news"))]
        brics_df = brics_df.merge(sent_m[["date"] + sent_cols], on="date", how="left")

    brics_df = brics_df[(brics_df["date"] >= "2010-01-01") & (brics_df["date"] <= "2026-08-01")].sort_values(["country", "date"]).reset_index(drop=True)
    brics_df["target_gold_return_next"] = brics_df.groupby("country")["Gold_Log_Return"].shift(-1)
    brics_df["target_oil_return_next"] = brics_df.groupby("country")["Oil_Log_Return"].shift(-1)
    brics_df["target_gold_vol_next"] = brics_df.groupby("country")["Gold_Vol_3m"].shift(-1)
    brics_df["target_oil_vol_next"] = brics_df.groupby("country")["Oil_Vol_3m"].shift(-1)

    brics_out = os.path.join(processed_dir, "unified_brics_panel_monthly.parquet")
    brics_df.to_parquet(brics_out, index=False)
    brics_df.to_csv(brics_out.replace(".parquet", ".csv"), index=False, encoding="utf-8")

    # Save missingness report
    miss_us = us_uk_df.isna().mean().mul(100).round(2).reset_index()
    miss_us.columns = ["column", "missing_pct"]
    miss_us.to_csv(os.path.join(reports_dir, "unified_us_uk_missingness.csv"), index=False)

    print(f"[Unified Builder] Saved US/UK monthly dataset: {us_uk_out} {us_uk_df.shape}")
    print(f"[Unified Builder] Saved BRICS+ monthly panel: {brics_out} {brics_df.shape}")
    return us_uk_df, brics_df


def build_unified_daily_dataset(
    interim_dir: str = "data/interim",
    processed_dir: str = "data/processed",
) -> Optional[pd.DataFrame]:
    """
    Build high-frequency daily dataset combining daily Gold (GC=F), WTI (CL=F), Brent (BZ=F),
    VIX (VIXCLS), Broad USD (DTWEXBGS), and daily GeoFinBERT US/UK/Global sentiment streams.
    Handles market holidays cleanly via trading-day calendar (no forward-lookahead).
    """
    daily_path = os.path.join(interim_dir, "global_daily_market.parquet")
    if not os.path.exists(daily_path):
        print("[Unified Builder] Daily market series not found; skipping daily unified build.")
        return None

    dm = pd.read_parquet(daily_path).sort_values("date").reset_index(drop=True)
    # Prefer Yahoo Gold (GC=F) & WTI (CL=F) / FRED DCOILWTICO fallback where close exists
    if "gold_daily_close" in dm.columns:
        dm["gold_price"] = dm["gold_daily_close"]
    if "wti_daily_close" in dm.columns and "wti_oil_daily" in dm.columns:
        dm["oil_price"] = dm["wti_daily_close"].combine_first(dm["wti_oil_daily"])
    elif "wti_daily_close" in dm.columns:
        dm["oil_price"] = dm["wti_daily_close"]
    elif "wti_oil_daily" in dm.columns:
        dm["oil_price"] = dm["wti_oil_daily"]

    # Filter strictly to active trading days where Gold or Oil price traded (excludes weekend rows)
    dm = dm[dm["gold_price"].notna() | dm["oil_price"].notna()].copy().reset_index(drop=True)
    dm["gold_price"] = dm["gold_price"].where(dm["gold_price"] > 0)
    dm["oil_price"] = dm["oil_price"].where(dm["oil_price"] > 0)

    dm["gold_return"] = np.log(dm["gold_price"] / dm["gold_price"].shift(1))
    dm["oil_return"] = np.log(dm["oil_price"] / dm["oil_price"].shift(1))

    # 5-day and 21-day causal realized volatility
    dm["gold_vol_5d"] = compute_realized_vol_series(dm["gold_return"], 5)
    dm["oil_vol_5d"] = compute_realized_vol_series(dm["oil_return"], 5)
    dm["gold_vol_21d"] = compute_realized_vol_series(dm["gold_return"], 21)
    dm["oil_vol_21d"] = compute_realized_vol_series(dm["oil_return"], 21)

    sent_d_path = os.path.join(interim_dir, "sentiment_features_daily.parquet")
    if os.path.exists(sent_d_path):
        sent_d = pd.read_parquet(sent_d_path)
        dm = dm.merge(sent_d, on="date", how="left")

    # Align monthly GPR / Macro conservatively on period start using causal forward-fill ONLY from prior/current published month
    us_uk_m_path = os.path.join(processed_dir, "unified_us_uk_monthly.parquet")
    if os.path.exists(us_uk_m_path):
        m_df = pd.read_parquet(us_uk_m_path)
        m_cols = [c for c in ("date", "gpr_global", "gpr_us", "gpr_uk", "gprt", "gpra", "us_epu", "uk_epu", "gepu_current") if c in m_df.columns]
        m_sub = m_df[m_cols].sort_values("date")
        # Lag monthly macro/GPR by 1 month on daily frame to prevent within-month release lookahead
        lag_cols = [c for c in m_cols if c != "date"]
        m_sub[lag_cols] = m_sub[lag_cols].shift(1)
        dm = pd.merge_asof(dm.sort_values("date"), m_sub, on="date", direction="backward")

    dm = dm[(dm["date"] >= "2010-01-01") & (dm["date"] <= "2026-08-31")].sort_values("date").reset_index(drop=True)
    dm["target_gold_return_next"] = dm["gold_return"].shift(-1)
    dm["target_oil_return_next"] = dm["oil_return"].shift(-1)
    dm["target_gold_vol_next"] = dm["gold_vol_5d"].shift(-1)
    dm["target_oil_vol_next"] = dm["oil_vol_5d"].shift(-1)

    out_path = os.path.join(processed_dir, "unified_us_uk_daily.parquet")
    dm.to_parquet(out_path, index=False)
    dm.to_csv(out_path.replace(".parquet", ".csv"), index=False, encoding="utf-8")
    print(f"[Unified Builder] Saved US/UK daily dataset: {out_path} {dm.shape}")
    return dm
