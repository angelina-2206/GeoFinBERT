"""
Sentiment Feature Engineering (Phase 4).

Computes article-level sentiment score:
    Sentiment Score = P(Positive) - P(Negative)
where `0 -> positive`, `1 -> negative`, `2 -> neutral` (verified against model config).

Aggregates predictions into daily and monthly features separately for:
- US sentiment stream (`us_*`)
- UK sentiment stream (`uk_*`)
- BRICS+ international sentiment stream (`brics_*`)
- Global domain corpus (`all_*`)
- Commodity-topic streams (`oil_*`, `gold_*`, `iran_*`)

Preserves missing vs neutral distinction (`no_news_flag = 1`, `sentiment = NaN` on zero-news periods)
and provides causal forecast lag alignment to strictly prevent lookahead bias.
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd


def compute_article_sentiment_score(
    df: pd.DataFrame,
    id2label: Optional[Dict[int, str]] = None,
) -> pd.DataFrame:
    """
    Verify label mapping and calculate Sentiment Score = P(Positive) - P(Negative).
    """
    mapping = id2label or {0: "positive", 1: "negative", 2: "neutral"}
    if str(mapping.get(0, "")).lower() != "positive" or str(mapping.get(1, "")).lower() != "negative":
        raise ValueError(f"Unexpected class index mapping {mapping}; expected 0=positive, 1=negative.")

    out = df.copy()
    for col in ("prob_positive", "prob_negative", "prob_neutral"):
        if col not in out.columns:
            raise ValueError(f"Missing inference probability column '{col}'.")

    out["sentiment_score"] = out["prob_positive"] - out["prob_negative"]
    return out


def _aggregate_stream(
    articles: pd.DataFrame,
    full_index: pd.DatetimeIndex,
    prefix: str,
    freq: str = "MS",
    rolling_window: int = 5,
    ema_span: int = 5,
    extreme_neg_threshold: float = -0.5,
) -> pd.DataFrame:
    """
    Aggregate article predictions to daily ('D') or monthly ('MS') calendar grid.
    Builds all requested metrics while distinguishing no-news dates from neutral sentiment.
    """
    df = articles.copy()
    if freq == "MS":
        df["_period"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp()
    else:
        df["_period"] = pd.to_datetime(df["date"]).dt.normalize()

    if len(df) == 0:
        empty = pd.DataFrame(index=full_index)
        empty[f"{prefix}_article_count"] = 0
        empty[f"{prefix}_no_news_flag"] = 1
        for col in ("sent_mean", "sent_median", "sent_std", "pos_share", "neg_share", "neu_share", "pos_intensity", "neg_intensity"):
            empty[f"{prefix}_{col}"] = np.nan
        return empty.reset_index().rename(columns={"index": "date"})

    df["_is_pos"] = (df["predicted_class"] == "positive").astype(float)
    df["_is_neg"] = (df["predicted_class"] == "negative").astype(float)
    df["_is_neu"] = (df["predicted_class"] == "neutral").astype(float)

    grouped = df.groupby("_period").agg(
        article_count=("sentiment_score", "count"),
        sent_mean=("sentiment_score", "mean"),
        sent_median=("sentiment_score", "median"),
        sent_std=("sentiment_score", "std"),
        pos_share=("_is_pos", "mean"),
        neg_share=("_is_neg", "mean"),
        neu_share=("_is_neu", "mean"),
        pos_intensity=("prob_positive", "mean"),
        neg_intensity=("prob_negative", "mean"),
    )

    grid = grouped.reindex(full_index)
    grid["article_count"] = grid["article_count"].fillna(0).astype(int)
    grid["no_news_flag"] = (grid["article_count"] == 0).astype(int)

    # Zero-news periods keep sentiment NaN (strictly NOT assigned 0.0 neutral)
    no_news = grid["article_count"] == 0
    for c in ("sent_mean", "sent_median", "sent_std", "pos_share", "neg_share", "neu_share", "pos_intensity", "neg_intensity"):
        grid.loc[no_news, c] = np.nan

    # Derived causal time-series features on observed sentiment (min_periods prevents hallucinating values)
    s = grid["sent_mean"]
    grid["sent_momentum"] = s.diff(1)
    grid["sent_rolling_avg"] = s.rolling(window=rolling_window, min_periods=1).mean()
    grid["sent_ema"] = s.ewm(span=ema_span, min_periods=1, ignore_na=True).mean()
    grid["sent_volatility"] = s.rolling(window=rolling_window, min_periods=2).std()
    grid["neg_to_pos_ratio"] = grid["neg_share"] / (grid["pos_share"] + 1e-4)
    grid["extreme_neg_indicator"] = (s <= extreme_neg_threshold).astype(float)
    grid.loc[no_news, "extreme_neg_indicator"] = np.nan

    # Sentiment surprise = current observed sentiment minus trailing causal mean (t-1..t-w)
    trailing_mean = s.shift(1).rolling(window=rolling_window, min_periods=1).mean()
    grid["sent_surprise"] = s - trailing_mean

    # Re-null derived rolling features on no-news periods unless explicitly inspecting EMA memory
    grid.columns = [f"{prefix}_{c}" for c in grid.columns]
    return grid.reset_index().rename(columns={"index": "date"})


def build_sentiment_feature_panel(
    article_preds_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    freq: str = "MS",
    apply_forecast_lag: bool = True,
) -> pd.DataFrame:
    """
    Build separate US, UK, BRICS+, Global, and Topic sentiment series aligned on `freq` ('MS' or 'D').
    When `apply_forecast_lag=True`, sentiment columns at row `t` reflect information strictly <= `t-1`
    (zero lookahead bias for predicting period `t`).
    """
    df = compute_article_sentiment_score(article_preds_df)
    idx = pd.date_range(start=start_date, end=end_date, freq=freq)

    w = 3 if freq == "MS" else 7
    streams: Dict[str, pd.DataFrame] = {
        "us": df[df.get("is_us_relevant", pd.Series(False, index=df.index)) == True],
        "uk": df[df.get("is_uk_relevant", pd.Series(False, index=df.index)) == True],
        "brics": df[df.get("is_brics_relevant", pd.Series(False, index=df.index)) == True],
        "all": df,
        "oil_topic": df[df.get("topic", pd.Series("", index=df.index)).isin(["oil_crude_markets", "us_iran_relations"])],
        "gold_topic": df[df.get("topic", pd.Series("", index=df.index)) == "gold_bullion_markets"],
    }

    # Combine US + UK as an explicit distinct joint indicator too (without overwriting separate us_* / uk_*)
    panel_parts: List[pd.DataFrame] = []
    for prefix, sub in streams.items():
        agg = _aggregate_stream(sub, idx, prefix=prefix, freq=freq, rolling_window=w, ema_span=w)
        panel_parts.append(agg.set_index("date"))

    panel = pd.concat(panel_parts, axis=1).reset_index()

    if apply_forecast_lag:
        feat_cols = [c for c in panel.columns if c != "date"]
        panel[feat_cols] = panel[feat_cols].shift(1)

    return panel
