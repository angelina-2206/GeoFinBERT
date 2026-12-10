"""Tests for sentiment probability sums, bounds, FinBERT mapping, and no-news distinction."""

import numpy as np
import pandas as pd
from geofinbert.sentiment.finbert_loader import verify_label_mapping
from geofinbert.sentiment.feature_engineering import compute_article_sentiment_score
from geofinbert.sentiment.aggregation import build_monthly_us_uk_sentiment
from geofinbert.sentiment.geography import classify_article_geography


def test_finbert_label_mapping_and_score_bounds():
    verify_label_mapping({0: "positive", 1: "negative", 2: "neutral"})
    df = pd.DataFrame({
        "date": ["2024-01-05", "2024-01-10", "2024-03-01"],
        "predicted_class": ["positive", "negative", "neutral"],
        "prob_positive": [0.85, 0.05, 0.15],
        "prob_negative": [0.05, 0.85, 0.15],
        "prob_neutral": [0.10, 0.10, 0.70],
        "is_us_relevant": [True, True, False],
        "is_uk_relevant": [False, False, True],
        "is_brics_relevant": [False, False, False],
        "topic": ["oil_crude_markets", "us_iran_relations", "gold_bullion_markets"],
    })
    prob_sum = df["prob_positive"] + df["prob_negative"] + df["prob_neutral"]
    assert np.allclose(prob_sum, 1.0)
    scored = compute_article_sentiment_score(df)
    assert (scored["sentiment_score"] >= -1.0).all() and (scored["sentiment_score"] <= 1.0).all()

    ms = build_monthly_us_uk_sentiment(scored, start_date="2024-01-01", end_date="2024-03-01")
    feb = ms[ms["date"] == "2024-02-01"].iloc[0]
    assert feb["us_no_news_flag"] == 1 and pd.isna(feb["US_SENT"])


def test_us_uk_origin_vs_discussed():
    geo = classify_article_geography("Bank of England raises rates on UK gilt worries.", source="marketwatch")
    assert geo["pub_country"] == "United States"
    assert geo["discussed_country"] == "United Kingdom"
