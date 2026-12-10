"""CLI Monthly US_SENT, UK_SENT & Country-Targeted Sentiment Feature Aggregation (Part 7.1-7.2)."""

import os
import pandas as pd

from geofinbert.sentiment.aggregation import build_monthly_us_uk_sentiment
from geofinbert.sentiment.country_attribution import build_country_targeted_sentiment_tables
from geofinbert.utils.reporting import export_table


def main():
    os.makedirs("data/sentiment", exist_ok=True)
    os.makedirs("reports/sentiment", exist_ok=True)

    art_path = "data/sentiment/article_level_sentiment.parquet"
    if not os.path.exists(art_path):
        art_path = "data/processed/article_sentiment_predictions.parquet"
    df = pd.read_parquet(art_path)

    monthly_sent = build_monthly_us_uk_sentiment(df, start_date="2010-01-01", end_date="2026-08-01", apply_forecast_lag=False)
    monthly_sent.to_parquet("data/sentiment/monthly_sentiment_features.parquet", index=False)
    monthly_sent.to_csv("data/sentiment/monthly_sentiment_features.csv", index=False, encoding="utf-8")

    # Country-targeted US vs UK origin breakdown for 11 BRICS+
    ct_tables = build_country_targeted_sentiment_tables(df)
    export_table(ct_tables["country_origin_summary"], "reports/sentiment/country_targeted_sentiment_summary")
    if not ct_tables["country_origin_monthly"].empty:
        ct_tables["country_origin_monthly"].to_parquet("data/sentiment/country_targeted_monthly.parquet", index=False)

    print(f"[Sentiment Features] Saved monthly US/UK sentiment ({monthly_sent.shape}) & BRICS+ targeted tables.")


if __name__ == "__main__":
    main()
