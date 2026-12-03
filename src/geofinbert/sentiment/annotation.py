"""
Human Annotation Workflow & Inter-Annotator Agreement (Cohen's Kappa).
Supports creating stratified pilot batches from unlabeled geopolitical/energy news
(excluding Financial PhraseBank and never substituting AI pseudo-labels for human ground truth).
"""

from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix


VALID_LABELS = {"positive": 0, "negative": 1, "neutral": 2}


def export_pilot_annotation_batch(
    unlabeled_df: pd.DataFrame,
    output_csv: str = "data/interim/annotation_pilot_batch.csv",
    target_size: int = 600,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Create a stratified pilot annotation sample balanced across domain topics
    and geographic streams (US, UK, BRICS+/Middle East) for independent human labeling.
    """
    df = unlabeled_df.copy()
    strata_cols = [c for c in ("topic", "discussed_country") if c in df.columns]
    if strata_cols:
        df["_stratum"] = df[strata_cols].astype(str).agg("_".join, axis=1)
        n_strata = df["_stratum"].nunique()
        per_stratum = max(1, target_size // max(1, n_strata))
        sampled = (
            df.groupby("_stratum", group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), per_stratum), random_state=seed))
            .reset_index(drop=True)
        )
        if len(sampled) > target_size:
            sampled = sampled.sample(n=target_size, random_state=seed).reset_index(drop=True)
    else:
        sampled = df.sample(n=min(len(df), target_size), random_state=seed).reset_index(drop=True)

    keep = [c for c in ("article_id", "date", "source", "topic", "pub_country", "discussed_country", "title", "text", "url") if c in sampled.columns]
    pilot = sampled[keep].copy()
    pilot["annotator_1_label"] = ""
    pilot["annotator_2_label"] = ""
    pilot["adjudicated_label"] = ""
    pilot["notes"] = ""

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    pilot.to_csv(output_csv, index=False, encoding="utf-8")
    return pilot


def compute_inter_annotator_agreement(
    annotated_df: pd.DataFrame,
    col1: str = "annotator_1_label",
    col2: str = "annotator_2_label",
) -> Dict[str, Any]:
    """
    Compute Cohen's kappa and document disagreement counts for double-annotated subset.
    Accepts integer (0,1,2) or string ('positive','negative','neutral') labels.
    """
    df = annotated_df[[col1, col2]].dropna().copy()
    map_fn = lambda v: VALID_LABELS[str(v).strip().lower()] if str(v).strip().lower() in VALID_LABELS else pd.to_numeric(v, errors="coerce")
    s1 = df[col1].apply(map_fn)
    s2 = df[col2].apply(map_fn)
    valid = s1.isin([0, 1, 2]) & s2.isin([0, 1, 2])
    s1, s2 = s1[valid].astype(int), s2[valid].astype(int)

    if len(s1) == 0:
        return {"n_double_annotated": 0, "cohens_kappa": None, "agreement_rate": None}

    kappa = float(cohen_kappa_score(s1, s2))
    agree = float((s1 == s2).mean())
    cm = confusion_matrix(s1, s2, labels=[0, 1, 2]).tolist()
    return {
        "n_double_annotated": int(len(s1)),
        "cohens_kappa": round(kappa, 4),
        "agreement_rate": round(agree, 4),
        "disagreement_count": int((s1 != s2).sum()),
        "confusion_matrix": cm,
    }


def filter_non_phrasebank_human_corpus(labeled_df: pd.DataFrame) -> pd.DataFrame:
    """
    Exclude Financial PhraseBank rows from evaluation when benchmarking against
    ProsusAI/FinBERT (which was pretrained on Financial PhraseBank).
    """
    if "source" not in labeled_df.columns:
        return labeled_df.copy()
    mask = ~labeled_df["source"].astype(str).str.lower().str.contains("phrasebank")
    return labeled_df[mask].reset_index(drop=True)
