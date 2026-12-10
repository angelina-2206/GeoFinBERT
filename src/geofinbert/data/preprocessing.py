"""
Economic & Financial Variable Transformations (Draft.pdf Section 5.2 & 5.4).
Enforces exact equations:
  - R_{j,t} = 100 * [ln(P_{j,t}) - ln(P_{j,t-1})]
  - DXYRET_t = 100 * ln(DXY_t / DXY_{t-1})
  - FXRET_{i,t} = 100 * ln(FX_{i,t} / FX_{i,t-1})
  - INF_{i,t} = 100 * (HCPI_M_{i,t} / HCPI_M_{i,t-12} - 1)
"""

import numpy as np
import pandas as pd


def compute_pct_log_return(price_series: pd.Series) -> pd.Series:
    """Compute monthly percentage logarithmic return: 100 * (ln(P_t) - ln(P_{t-1}))."""
    s = pd.to_numeric(price_series, errors="coerce")
    s = s.where(s > 0)
    return 100.0 * np.log(s / s.shift(1))


def compute_yoy_inflation_from_cpi(cpi_series: pd.Series) -> pd.Series:
    """Compute YoY CPI inflation: INF_t = 100 * (HCPI_t / HCPI_{t-12} - 1)."""
    s = pd.to_numeric(cpi_series, errors="coerce")
    s = s.where(s > 0)
    return 100.0 * ((s / s.shift(12)) - 1.0)


def compute_realized_volatility_from_returns(ret_series: pd.Series, window: int = 3) -> pd.Series:
    """Causal rolling realized volatility of percentage log returns (zero lookahead)."""
    return pd.to_numeric(ret_series, errors="coerce").rolling(
        window=window, min_periods=max(2, window // 2)
    ).std()


def transform_country_panel_variables(country_df: pd.DataFrame) -> pd.DataFrame:
    """Add exact percentage log changes for FX and country commodity series."""
    df = country_df.sort_values(["country", "date"]).copy()
    if "fx_usd" in df.columns:
        df["fx_log_change_pct"] = df.groupby("country")["fx_usd"].transform(compute_pct_log_return)
    if "Gold_USD_per_oz" in df.columns:
        df["gold_pct_return"] = df.groupby("country")["Gold_USD_per_oz"].transform(compute_pct_log_return)
        df["gold_vol_3m_pct"] = df.groupby("country")["gold_pct_return"].transform(
            lambda s: compute_realized_volatility_from_returns(s, 3)
        )
    if "Oil_USD_per_barrel" in df.columns:
        df["oil_pct_return"] = df.groupby("country")["Oil_USD_per_barrel"].transform(compute_pct_log_return)
        df["oil_vol_3m_pct"] = df.groupby("country")["oil_pct_return"].transform(
            lambda s: compute_realized_volatility_from_returns(s, 3)
        )
    return df
