"""
Article-Level Sentiment Inference Pipeline (Part 7 & Draft.pdf Eq. 2).
Wraps GeoFinBERT inference with S_k = P(Positive) - P(Negative) and full provenance columns.
"""

from typing import Optional
import pandas as pd

from geofinbert.inference import GeoFinBERTInferencePipeline, ID2LABEL
from geofinbert.sentiment.finbert_loader import load_geofinbert_classifier, verify_label_mapping
from geofinbert.sentiment.country_attribution import attribute_origin_and_target_countries
from geofinbert.sentiment.topic_classification import add_granular_topics
from geofinbert.sentiment.feature_engineering import compute_article_sentiment_score


def score_news_corpus(
    df: pd.DataFrame,
    model_path: str = "models/checkpoints/GeoFinBERT",
    batch_size: int = 32,
    max_seq_length: int = 128,
    max_articles: Optional[int] = None,
) -> pd.DataFrame:
    """Run batched sentiment classification and provenance tagging on news corpus."""
    work = df.copy()
    if max_articles and len(work) > max_articles:
        work = work.iloc[:max_articles].copy()

    work = attribute_origin_and_target_countries(work, text_col="text")
    work = add_granular_topics(work, text_col="text")

    _, _, resolved_path = load_geofinbert_classifier(model_path)
    pipe = GeoFinBERTInferencePipeline(model_dir_or_name=resolved_path, device="auto", max_length=max_seq_length)
    verify_label_mapping(getattr(pipe.model.config, "id2label", ID2LABEL))

    preds = pipe.predict_batch(work["text"].astype(str).tolist(), batch_size=batch_size)
    work["predicted_class"] = [p["prediction"] for p in preds]
    work["predicted_label_id"] = [p["label_id"] for p in preds]
    work["confidence"] = [p["confidence"] for p in preds]
    work["prob_positive"] = [p["probabilities"]["positive"] for p in preds]
    work["prob_negative"] = [p["probabilities"]["negative"] for p in preds]
    work["prob_neutral"] = [p["probabilities"]["neutral"] for p in preds]
    work["model_checkpoint_used"] = resolved_path

    work = compute_article_sentiment_score(work, id2label=ID2LABEL)
    # Alias continuous score to S_k matching Draft.pdf Eq. 2
    work["S_k"] = work["sentiment_score"]
    return work
