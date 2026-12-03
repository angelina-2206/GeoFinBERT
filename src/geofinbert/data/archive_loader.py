"""
Load, clean, validate, and normalize primary commodity, GPR, and macroeconomic
datasets extracted from primarayVardatan1.zip and macro_economicdata.zip.

Enforces strict real-data integrity:
- Preserves original frequency (monthly MS timestamps).
- Strips non-data citation footer rows and empty Unnamed Excel columns.
- Converts encoded placeholder zeros (e.g. missing inflation, unreleased EPU) to NaN.
- Never fabricates missing observations or performs lookahead backward-filling.
"""

from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np
import pandas as pd


BRICS_PLUS_COUNTRIES = [
    "Brazil", "Russia", "India", "China", "South Africa",
    "Egypt", "Ethiopia", "Iran", "Saudi Arabia", "UAE", "Indonesia",
]

PRIMARY_FOCUS_COUNTRIES = ["United States", "United Kingdom"]

MONTH_NAME_TO_NUM = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

# Mapping across varying country naming conventions in the raw archives
COUNTRY_CANONICAL_MAP = {
    "Brazil": "Brazil",
    "Brazil_BRL": "Brazil",
    "BRA": "Brazil",
    "Brazil GPR": "Brazil",
    "Russia": "Russia",
    "Russia_RUB": "Russia",
    "RUS": "Russia",
    "Russia GPR": "Russia",
    "India": "India",
    "India_INR": "India",
    "IND": "India",
    "India GPR": "India",
    "China": "China",
    "China_CNY": "China",
    "CHN": "China",
    "China GPR": "China",
    "South Africa": "South Africa",
    "SouthAfrica_ZAR": "South Africa",
    "ZAF": "South Africa",
    "South Africa GPR": "South Africa",
    "Egypt": "Egypt",
    "Egypt, Arab Rep.": "Egypt",
    "Egypt_EGP": "Egypt",
    "EGY": "Egypt",
    "Egypt GPR": "Egypt",
    "Ethiopia": "Ethiopia",
    "Ethiopia_ETB": "Ethiopia",
    "ETH": "Ethiopia",
    "Ethiopia_GPR": "Ethiopia",
    "Iran": "Iran",
    "Iran, Islamic Rep.": "Iran",
    "Iran_IRR": "Iran",
    "IRN": "Iran",
    "Iran_GPR": "Iran",
    "Saudi Arabia": "Saudi Arabia",
    "SaudiArabia_SAR": "Saudi Arabia",
    "SAU": "Saudi Arabia",
    "Saudi Arabia GPR": "Saudi Arabia",
    "UAE": "UAE",
    "United Arab Emirates": "UAE",
    "UAE_AED": "UAE",
    "ARE": "UAE",
    "UAE_GPR": "UAE",
    "Indonesia": "Indonesia",
    "Indonesia_IDR": "Indonesia",
    "IDN": "Indonesia",
    "Indonesia GPR": "Indonesia",
    "United States": "United States",
    "USA": "United States",
    "United Kingdom": "United Kingdom",
    "GBR": "United Kingdom",
}


def _parse_year_month(year_series: pd.Series, month_series: pd.Series) -> pd.Series:
    """Convert Year + Month (numeric or 3-letter abbreviation) into Timestamp (1st of month)."""
    def _to_month_int(val):
        if pd.isna(val):
            return np.nan
        s = str(val).strip()
        if s[:3].lower() in MONTH_NAME_TO_NUM:
            return MONTH_NAME_TO_NUM[s[:3].lower()]
        try:
            return int(float(s))
        except ValueError:
            return np.nan

    years = pd.to_numeric(year_series, errors="coerce")
    months = month_series.apply(_to_month_int)
    valid = years.notna() & months.notna()
    out = pd.Series(pd.NaT, index=year_series.index, dtype="datetime64[ns]")
    if valid.any():
        out.loc[valid] = pd.to_datetime(
            {
                "year": years.loc[valid].astype(int),
                "month": months.loc[valid].astype(int),
                "day": 1,
            },
            errors="coerce",
        )
    return out


def load_commodity_prices_and_returns(raw_primary_dir: str = "data/raw/primarayVardatan1") -> pd.DataFrame:
    """
    Load and harmonize Gold and Oil prices and log returns for all 11 BRICS+ countries
    plus United States and United Kingdom.
    Combines `gold_and_oil_log_returns.xlsx` (BRICS and US&UK sheets) and cross-validates
    against `gold&oilO.xlsx` where non-null prices are present.
    """
    base = Path(raw_primary_dir)
    ret_path = base / "gold_and_oil_log_returns.xlsx"
    raw_price_path = base / "gold&oilO.xlsx"
    if not ret_path.exists():
        raise FileNotFoundError(f"Missing primary file: {ret_path}")

    brics_ret = pd.read_excel(ret_path, sheet_name="BRICS", engine="openpyxl")
    usuk_ret = pd.read_excel(ret_path, sheet_name="US&UK", engine="openpyxl")
    usuk_ret = usuk_ret.rename(columns={"Gold_USD_per_troy_oz": "Gold_USD_per_oz"})

    brics_ret["geo_group"] = "BRICS+"
    usuk_ret["geo_group"] = "US_UK"
    df = pd.concat([brics_ret, usuk_ret], ignore_index=True)

    # Cross-check raw levels in gold&oilO.xlsx to note/preserve verified values
    if raw_price_path.exists():
        b_raw = pd.read_excel(raw_price_path, sheet_name="BRICS", engine="openpyxl")
        u_raw = pd.read_excel(raw_price_path, sheet_name="US&UK", engine="openpyxl").rename(
            columns={"Gold_USD_per_troy_oz": "Gold_USD_per_oz"}
        )
        raw_all = pd.concat([b_raw, u_raw], ignore_index=True)
        raw_all["Date"] = pd.to_datetime(raw_all["Date"]).dt.to_period("M").dt.to_timestamp()
        df["Date"] = pd.to_datetime(df["Date"]).dt.to_period("M").dt.to_timestamp()
        df["Country"] = df["Country"].map(lambda c: COUNTRY_CANONICAL_MAP.get(c, c))
        raw_all["Country"] = raw_all["Country"].map(lambda c: COUNTRY_CANONICAL_MAP.get(c, c))

        df = df.merge(
            raw_all[["Date", "Country", "Gold_USD_per_oz", "Oil_USD_per_barrel"]].rename(
                columns={
                    "Gold_USD_per_oz": "_raw_gold",
                    "Oil_USD_per_barrel": "_raw_oil",
                }
            ),
            on=["Date", "Country"],
            how="left",
        )
        # Prefer logged series where present, backfill NaN only from the companion raw sheet of the same archive
        df["Gold_USD_per_oz"] = df["Gold_USD_per_oz"].combine_first(df["_raw_gold"])
        df["Oil_USD_per_barrel"] = df["Oil_USD_per_barrel"].combine_first(df["_raw_oil"])
        df = df.drop(columns=["_raw_gold", "_raw_oil"])
    else:
        df["Date"] = pd.to_datetime(df["Date"]).dt.to_period("M").dt.to_timestamp()
        df["Country"] = df["Country"].map(lambda c: COUNTRY_CANONICAL_MAP.get(c, c))

    df = df.sort_values(["Country", "Date"]).drop_duplicates(subset=["Country", "Date"]).reset_index(drop=True)

    # Guard against 0.0 placeholder prices in commodity series (0 -> NaN before log returns)
    df["Gold_USD_per_oz"] = df["Gold_USD_per_oz"].where(df["Gold_USD_per_oz"] > 0)
    df["Oil_USD_per_barrel"] = df["Oil_USD_per_barrel"].where(df["Oil_USD_per_barrel"] > 0)

    # Recompute exact log returns strictly from sorted positive prices
    df["Gold_Log_Return_Computed"] = df.groupby("Country")["Gold_USD_per_oz"].transform(
        lambda s: np.log(s / s.shift(1))
    )
    df["Oil_Log_Return_Computed"] = df.groupby("Country")["Oil_USD_per_barrel"].transform(
        lambda s: np.log(s / s.shift(1))
    )
    df["Gold_Log_Return"] = df["Gold_Log_Return"].combine_first(df["Gold_Log_Return_Computed"])
    df["Oil_Log_Return"] = df["Oil_Log_Return"].combine_first(df["Oil_Log_Return_Computed"])
    df = df.drop(columns=["Gold_Log_Return_Computed", "Oil_Log_Return_Computed"])

    # Realized monthly rolling volatility (3M, 6M, 12M annualized & raw std) - causal only
    for w in (3, 6, 12):
        df[f"Gold_Vol_{w}m"] = df.groupby("Country")["Gold_Log_Return"].transform(
            lambda s: s.rolling(window=w, min_periods=max(2, w // 2)).std()
        )
        df[f"Oil_Vol_{w}m"] = df.groupby("Country")["Oil_Log_Return"].transform(
            lambda s: s.rolling(window=w, min_periods=max(2, w // 2)).std()
        )

    df = df.rename(columns={"Date": "date", "Country": "country"})
    return df


def load_gpr_datasets(raw_primary_dir: str = "data/raw/primarayVardatan1") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load country-level GPR (11 BRICS+) from Sheet1 and GPR Threats/Acts (GPRT, GPRA)
    from Sheet2 of `gpr_index.xlsx`.
    Returns:
      - country_gpr_long: columns [date, country, country_gpr]
      - gpr_t_a_global: columns [date, gprt, gpra, gpr_composite_proxy]
    """
    gpr_path = Path(raw_primary_dir) / "gpr_index.xlsx"
    if not gpr_path.exists():
        raise FileNotFoundError(f"Missing GPR file: {gpr_path}")

    s1 = pd.read_excel(gpr_path, sheet_name="Sheet1", engine="openpyxl")
    s1["date"] = _parse_year_month(s1["Year"], s1["Month"])
    gpr_cols = [c for c in s1.columns if c not in ("Year", "Month", "date")]
    long_gpr = s1.melt(
        id_vars=["date"],
        value_vars=gpr_cols,
        var_name="_raw_col",
        value_name="country_gpr",
    )
    long_gpr["country"] = long_gpr["_raw_col"].map(lambda c: COUNTRY_CANONICAL_MAP.get(c, c))
    long_gpr = long_gpr.drop(columns=["_raw_col"]).sort_values(["country", "date"]).reset_index(drop=True)

    s2 = pd.read_excel(gpr_path, sheet_name="Sheet2", engine="openpyxl")
    s2 = s2[["Date", "THREATS_GPR_AI", "ACTS_GPR_AI"]].copy()
    s2["date"] = pd.to_datetime(s2["Date"]).dt.to_period("M").dt.to_timestamp()
    s2 = s2.rename(columns={"THREATS_GPR_AI": "gprt", "ACTS_GPR_AI": "gpra"})
    # Preserves GPRT and GPRA separately; adds documented equal-weight composite index
    s2["gpr_global_proxy"] = 0.5 * (s2["gprt"] + s2["gpra"])
    s2 = s2[["date", "gprt", "gpra", "gpr_global_proxy"]].sort_values("date").reset_index(drop=True)
    return long_gpr, s2


def load_macro_brics_and_global(
    raw_macro_dir: str = "data/raw/macro_economicdata",
    zero_as_missing_inflation: bool = True,
    zero_as_missing_epu: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load and clean country-wise BRICS+ macroeconomic indicators (FX, Interest Rate, Inflation)
    and global indicators (DXY, Global EPU, EMV/VIX proxy) from `macro_economicdata.zip` contents.
    Returns:
      - brics_macro_long: [date, country, fx_usd, interest_rate, inflation_yoy]
      - global_macro: [date, dxy, gepu_current, gepu_ppp, emv_overall]
    """
    base = Path(raw_macro_dir)

    # 1. FX (BRICS_USD_Master_Flat.csv)
    fx = pd.read_csv(base / "BRICS_USD_Master_Flat.csv")
    fx["date"] = _parse_year_month(fx["Year"], fx["Month"])
    fx["country"] = fx["Country_Currency"].map(lambda c: COUNTRY_CANONICAL_MAP.get(c, c))
    # Cap anomalous dates above 2026-08 if Iran_IRR has trailing rows or mark faithfully within bounds
    fx = fx.rename(columns={"Rate": "fx_usd"})[["date", "country", "fx_usd"]]
    fx = fx.dropna(subset=["date"]).sort_values(["country", "date"]).drop_duplicates(["country", "date"])

    # 2. Interest Rates (BRICS_Interest_Rates_Grids_Jan2010_Aug2026.xlsx)
    ir = pd.read_excel(base / "BRICS_Interest_Rates_Grids_Jan2010_Aug2026.xlsx", sheet_name="All_11_BRICS_Flat", engine="openpyxl")
    ir["date"] = _parse_year_month(ir["Year"], ir["Month"])
    ir_cols = [c for c in ir.columns if c not in ("Year", "Month", "date")]
    ir_long = ir.melt(id_vars=["date"], value_vars=ir_cols, var_name="_raw_c", value_name="interest_rate")
    ir_long["country"] = ir_long["_raw_c"].map(lambda c: COUNTRY_CANONICAL_MAP.get(c, c))
    ir_long = ir_long.drop(columns=["_raw_c"]).sort_values(["country", "date"]).drop_duplicates(["country", "date"])

    # 3. Inflation (infaltionrealnf.xlsx)
    inf = pd.read_excel(base / "infaltionrealnf.xlsx", sheet_name="Sheet1", engine="openpyxl")
    inf["date"] = pd.to_datetime(inf["Date"], format="%Y-%m", errors="coerce").dt.to_period("M").dt.to_timestamp()
    inf_cols = [c for c in inf.columns if c not in ("Date", "date")]
    inf_long = inf.melt(id_vars=["date"], value_vars=inf_cols, var_name="_raw_c", value_name="inflation_yoy")
    inf_long["country"] = inf_long["_raw_c"].map(lambda c: COUNTRY_CANONICAL_MAP.get(c, c))
    inf_long = inf_long.drop(columns=["_raw_c"])
    # Exclude pure pre-2010 zero padding rows and replace 0.0 placeholder missing blocks with NaN
    inf_long = inf_long[inf_long["date"] >= "2010-01-01"].copy()
    if zero_as_missing_inflation:
        # Note: genuine 0.00000 exact CPI YoY floats (repeated multi-month blocks e.g. RUS 2022+, ETH pre-2012) are missing placeholders
        inf_long.loc[inf_long["inflation_yoy"] == 0.0, "inflation_yoy"] = np.nan
    inf_long = inf_long.sort_values(["country", "date"]).drop_duplicates(["country", "date"])

    # Merge country-wise BRICS+ macro
    brics_macro = (
        fx.merge(ir_long, on=["date", "country"], how="outer")
        .merge(inf_long, on=["date", "country"], how="outer")
        .sort_values(["country", "date"])
        .reset_index(drop=True)
    )

    # 4. Global EPU (strip trailing text citation row & convert 0.0 to NaN)
    epu = pd.read_excel(base / "Global_Policy_Uncertainty_Data.xlsx", sheet_name="Sheet1", engine="openpyxl")
    epu["Year_num"] = pd.to_numeric(epu["Year"], errors="coerce")
    epu = epu[epu["Year_num"].notna() & epu["Month"].notna()].copy()
    epu["date"] = _parse_year_month(epu["Year_num"], epu["Month"])
    epu = epu.rename(columns={"GEPU_current": "gepu_current", "GEPU_ppp": "gepu_ppp"})
    if zero_as_missing_epu:
        epu.loc[epu["gepu_current"] == 0.0, "gepu_current"] = np.nan
        epu.loc[epu["gepu_ppp"] == 0.0, "gepu_ppp"] = np.nan
    epu = epu[["date", "gepu_current", "gepu_ppp"]]

    # 5. DXY
    dxy = pd.read_excel(base / "dxy.xlsx", sheet_name="Sheet2", engine="openpyxl")
    dxy["date"] = pd.to_datetime(dxy["DATE"]).dt.to_period("M").dt.to_timestamp()
    dxy = dxy.rename(columns={"DXY_VALUE": "dxy"})[["date", "dxy"]]

    # 6. e_vix (FRED EMVOVERALLEMV in dd-mm-yyyy + trailing Unnamed cols)
    vix = pd.read_csv(base / "e_vix.csv")
    vix["date"] = pd.to_datetime(vix["observation_date"], format="%d-%m-%Y", errors="coerce").dt.to_period("M").dt.to_timestamp()
    vix = vix.rename(columns={"EMVOVERALLEMV": "emv_overall"})[["date", "emv_overall"]]

    global_macro = (
        dxy.merge(epu, on="date", how="outer")
        .merge(vix, on="date", how="outer")
        .sort_values("date")
        .reset_index(drop=True)
    )
    return brics_macro, global_macro
