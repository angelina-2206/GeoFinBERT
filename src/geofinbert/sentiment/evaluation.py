"""
Supervised Sentiment Classifier Evaluation on Held-Out Human-Labelled Data (Part 7).
Excludes Financial PhraseBank rows when testing ProsusAI/FinBERT to prevent benchmark contamination.
"""

from typing import Any, Dict
import pandas as pd
from geofinbert.evaluation.metrics import compute_classification_metrics
from geofinbert.sentiment.annotation import filter_non_phrasebank_human_corpus


def evaluate_sentiment_predictions(
    df_labeled_with_preds: pd.DataFrame,
    true_col: str = "label",
    pred_col: str = "predicted_label_id",
    exclude_phrasebank: bool = True,
) -> Dict[str, Any]:
    """Compute Accuracy, Macro/Weighted F1, Per-Class F1, Confusion Matrix, and Class Distribution."""
    df = filter_non_phrasebank_human_corpus(df_labeled_with_preds) if exclude_phrasebank else df_labeled_with_preds.copy()
    metrics = compute_classification_metrics(df[true_col].astype(int).tolist(), df[pred_col].astype(int).tolist())
    metrics["true_class_distribution"] = df[true_col].value_counts().to_dict()
    metrics["n_evaluated"] = int(len(df))
    metrics["phrasebank_excluded"] = exclude_phrasebank
    return metrics
