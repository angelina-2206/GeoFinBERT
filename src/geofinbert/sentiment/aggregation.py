"""
Monthly US_SENT, UK_SENT, and Domain Sentiment Feature Aggregation (Draft.pdf Eq. 3 & Part 7.1).
Distinguishes missing sentiment on zero-news months (`no_news_flag = 1`, `NaN`) from neutral `0.0`.
"""

import pandas as pd
from geofinbert.sentiment.feature_engineering import build_sentiment_feature_panel


def build_monthly_us_uk_sentiment(
    scored_df: pd.DataFrame,
    start_date: str = "2010-01-01",
    end_date: str = "2026-08-01",
    apply_forecast_lag: bool = False,
) -> pd.DataFrame:
    """
    Aggregate article predictions into monthly US_SENT and UK_SENT streams plus volume,
    positive/negative/neutral shares, volatility, rolling avg, momentum, and extreme negative flag.
    """
    panel = build_sentiment_feature_panel(
        scored_df,
        start_date=start_date,
        end_date=end_date,
        freq="MS",
        apply_forecast_lag=apply_forecast_lag,
    )
    # Add canonical Draft.pdf column aliases US_SENT & UK_SENT alongside detailed us_* / uk_* cols
    if "us_sent_mean" in panel.columns:
        panel["US_SENT"] = panel["us_sent_mean"]
    if "uk_sent_mean" in panel.columns:
        panel["UK_SENT"] = panel["uk_sent_mean"]
    return panel
