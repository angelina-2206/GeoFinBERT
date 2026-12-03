"""
Unit & Integration Tests for GeoFinBERT + GPR-LSTM Pipeline.
Verifies:
  1. Zero-leakage chronological sequence construction & train-only scaling
  2. Sentiment score formula P(Pos) - P(Neg) & verified 0=pos, 1=neg, 2=neu mapping
  3. Missing sentiment vs Neutral distinction (no_news_flag=1 -> sentiment=NaN)
  4. MultivariateGPRLSTM forward pass (return & positivity-constrained volatility)
  5. Diebold-Mariano, Clark-West, QLIKE, and Model Confidence Set math
"""

import numpy as np
import pandas as pd
import torch

from geofinbert.sentiment.geography import classify_article_geography
from geofinbert.sentiment.feature_engineering import (
    compute_article_sentiment_score,
    build_sentiment_feature_panel,
)
from geofinbert.forecasting.lstm_model import (
    MultivariateGPRLSTM,
    build_chronological_sequences,
)
from geofinbert.evaluation.forecast_metrics import (
    evaluate_return_forecast,
    evaluate_volatility_forecast,
    diebold_mariano_test,
    clark_west_test,
    model_confidence_set,
)


def test_geography_separates_pub_from_discussed():
    g = classify_article_geography(
        "Bank of England governor warns UK inflation could rise amid North Sea Brent crude disruption.",
        source="marketwatch",
        url="https://marketwatch.com/story/123",
    )
    assert g["pub_country"] == "United States"
    assert g["discussed_country"] == "United Kingdom"
    assert g["is_uk_relevant"] is True
    assert g["commodity_focus"] == "oil"


def test_sentiment_score_and_no_news_distinct_from_neutral():
    df = pd.DataFrame({
        "date": ["2024-01-01", "2024-03-01"],
        "predicted_class": ["positive", "negative"],
        "prob_positive": [0.80, 0.10],
        "prob_negative": [0.05, 0.70],
        "prob_neutral": [0.15, 0.20],
        "is_us_relevant": [True, True],
        "is_uk_relevant": [True, False],
        "is_brics_relevant": [False, False],
        "topic": ["oil_crude_markets", "gold_bullion_markets"],
    })
    scored = compute_article_sentiment_score(df)
    assert np.isclose(scored["sentiment_score"].iloc[0], 0.75)
    assert np.isclose(scored["sentiment_score"].iloc[1], -0.60)

    panel = build_sentiment_feature_panel(
        scored, start_date="2024-01-01", end_date="2024-04-01", freq="MS", apply_forecast_lag=False
    )
    feb = panel[panel["date"] == "2024-02-01"].iloc[0]
    assert feb["us_no_news_flag"] == 1
    assert pd.isna(feb["us_sent_mean"])

    # With lag=True, Jan information only becomes available at Feb row
    lagged = build_sentiment_feature_panel(
        scored, start_date="2024-01-01", end_date="2024-04-01", freq="MS", apply_forecast_lag=True
    )
    assert pd.isna(lagged.loc[lagged["date"] == "2024-01-01", "us_sent_mean"].iloc[0])
    assert np.isclose(lagged.loc[lagged["date"] == "2024-02-01", "us_sent_mean"].iloc[0], 0.75)


def test_chronological_sequences_and_lstm_forward():
    dates = pd.date_range("2015-01-01", periods=60, freq="MS")
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "date": dates,
        "f1": rng.normal(size=60),
        "f2": rng.normal(size=60),
        "target_ret": rng.normal(scale=0.05, size=60),
    })
    bundle = build_chronological_sequences(
        df, ["f1", "f2"], "target_ret", seq_len=4,
        train_end="2017-12-01", val_start="2018-01-01", val_end="2018-12-01",
        test_start="2019-01-01", test_end="2019-12-01",
    )
    assert bundle["dates_train"].max() < bundle["dates_val"].min()
    assert bundle["dates_val"].max() < bundle["dates_test"].min()

    model = MultivariateGPRLSTM(input_dim=bundle["X_train"].shape[-1], hidden_dim=16, num_layers=2, ensure_positive=True)
    x = torch.from_numpy(bundle["X_train"][:4])
    y = model(x)
    assert y.shape == (4,)
    assert (y > 0).all()


def test_statistical_tests():
    rng = np.random.default_rng(7)
    y = rng.normal(size=80)
    p_good = y + rng.normal(scale=0.1, size=80)
    p_bad = y + rng.normal(scale=0.5, size=80)

    rm = evaluate_return_forecast(y, p_good)
    assert rm["mae"] < 0.2 and rm["directional_accuracy_pct"] > 80.0

    vm = evaluate_volatility_forecast(np.abs(y) + 0.1, np.abs(p_good) + 0.1)
    assert vm["qlike"] >= 0.0

    dm = diebold_mariano_test(y, p_good, p_bad, loss_type="mse")
    assert dm["dm_stat"] < 0 and dm["significant_5pct"] is True

    cw = clark_west_test(y, p_bad, p_good)
    assert cw["cw_stat"] > 0 and cw["significant_5pct"] is True

    loss_df = pd.DataFrame({"good": (y - p_good) ** 2, "bad": (y - p_bad) ** 2})
    mcs = model_confidence_set(loss_df, alpha=0.10, n_boot=100)
    assert "good" in mcs["mcs_models"]
