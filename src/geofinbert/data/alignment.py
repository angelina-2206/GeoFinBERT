"""
Frequency Alignment & Information-Origin Safety (Draft.pdf Section 5.4.5).
Distinguishes monthly observation reference dates from forecast-origin availability.
Implements exact VIX monthly average aggregation: VIX_t = (1/N_t) * sum(VIX_{t,d}).
"""

import numpy as np
import pandas as pd


def aggregate_daily_to_monthly_mean(
    daily_df: pd.DataFrame,
    date_col: str = "date",
    value_cols: list = None,
) -> pd.DataFrame:
    """Aggregate daily market observations to monthly MS timestamps via arithmetic mean."""
    df = daily_df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    df["month"] = df[date_col].dt.to_period("M").dt.to_timestamp()
    cols = value_cols or [c for c in df.columns if c not in (date_col, "month")]
    return df.groupby("month", as_index=False)[cols].mean().rename(columns={"month": "date"})


def compute_monthly_realized_vol_from_daily(
    daily_df: pd.DataFrame,
    price_col: str,
    date_col: str = "date",
    out_col: str = "realized_vol",
) -> pd.DataFrame:
    """
    Compute monthly realized volatility RV_t = sqrt(sum(r_{t,d}^2)) from daily percentage log returns.
    Standard financial econometrics estimator (Andersen et al. / Corsi HAR-RV convention).
    """
    df = daily_df[[date_col, price_col]].dropna().copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col)
    df = df[df[price_col] > 0].copy()
    df["ret_d"] = 100.0 * np.log(df[price_col] / df[price_col].shift(1))
    df["month"] = df[date_col].dt.to_period("M").dt.to_timestamp()
    rv = (
        df.dropna(subset=["ret_d"])
        .groupby("month", as_index=False)
        .agg(**{out_col: ("ret_d", lambda x: float(np.sqrt(np.sum(x ** 2))))})
        .rename(columns={"month": "date"})
    )
    return rv


def enforce_forecast_origin_lag(df: pd.DataFrame, feature_cols: list, lag: int = 1) -> pd.DataFrame:
    """Shift predictor columns strictly by `lag` periods so row t only uses info <= t - lag."""
    out = df.copy()
    valid = [c for c in feature_cols if c in out.columns]
    out[valid] = out[valid].shift(lag)
    return out
