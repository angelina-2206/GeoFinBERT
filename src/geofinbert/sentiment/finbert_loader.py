"""Unified FinBERT & GeoFinBERT checkpoint loader with label-mapping verification."""

import os
from typing import Dict, Tuple
import torch
from transformers import BertTokenizer

from geofinbert.models.classifier import GeoFinBERTForSequenceClassification, build_classifier_model

EXPECTED_ID2LABEL: Dict[int, str] = {0: "positive", 1: "negative", 2: "neutral"}


def verify_label_mapping(id2label: Dict) -> Dict[int, str]:
    """Ensure model class index mapping matches 0=positive, 1=negative, 2=neutral."""
    norm = {int(k): str(v).lower() for k, v in id2label.items()} if id2label else EXPECTED_ID2LABEL
    if norm.get(0) != "positive" or norm.get(1) != "negative":
        raise ValueError(f"Incompatible sentiment label mapping {norm}; expected 0=positive, 1=negative, 2=neutral.")
    return norm


def load_geofinbert_classifier(
    checkpoint_or_name: str = "models/checkpoints/GeoFinBERT",
    fallback_name: str = "ProsusAI/finbert",
) -> Tuple[GeoFinBERTForSequenceClassification, BertTokenizer, str]:
    """Load best available GeoFinBERT checkpoint cleanly with verified class mapping."""
    if os.path.exists(os.path.join(checkpoint_or_name, "pytorch_model.bin")):
        model = GeoFinBERTForSequenceClassification.from_pretrained(checkpoint_or_name)
        tokenizer = BertTokenizer.from_pretrained(checkpoint_or_name)
        source_used = checkpoint_or_name
    elif os.path.exists("models/checkpoints/GeoFinBERT-smoke/pytorch_model.bin"):
        smoke_dir = "models/checkpoints/GeoFinBERT-smoke"
        model = GeoFinBERTForSequenceClassification.from_pretrained(smoke_dir)
        tokenizer = BertTokenizer.from_pretrained(smoke_dir)
        source_used = smoke_dir
    else:
        model, tokenizer = build_classifier_model(fallback_name, num_labels=3, is_dapt_checkpoint=False, local_files_only=False)
        source_used = fallback_name

    verify_label_mapping(getattr(model.config, "id2label", EXPECTED_ID2LABEL))
    return model, tokenizer, source_used
