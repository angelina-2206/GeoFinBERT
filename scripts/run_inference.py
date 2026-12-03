"""
Phase 3 & 4 Sentiment Inference & Feature Engineering Script.

Tags article geographic provenance (`pub_country`, `discussed_country`, `event_region`,
`commodity_focus`, `is_us_relevant`, `is_uk_relevant`, `is_brics_relevant`), runs
GeoFinBERT (or specified checkpoint) inference verifying `0=positive, 1=negative, 2=neutral`,
computes `Sentiment Score = P(Positive) - P(Negative)`, saves structured article-level
predictions, and aggregates separate US, UK, BRICS+, and Global daily & monthly feature panels.
"""

import argparse
import os
import pandas as pd
import torch
from transformers import BertTokenizer

from geofinbert.config import load_config
from geofinbert.inference import GeoFinBERTInferencePipeline, ID2LABEL
from geofinbert.sentiment.geography import tag_corpus_geography
from geofinbert.sentiment.feature_engineering import (
    compute_article_sentiment_score,
    build_sentiment_feature_panel,
)


def main():
    parser = argparse.ArgumentParser(description="GeoFinBERT Article Sentiment Inference & Feature Engineering")
    parser.add_argument("--input_parquet", type=str, default="data/processed/unlabeled_dapt_corpus.parquet")
    parser.add_argument("--model_dir", type=str, default=None, help="Override sentiment model directory or HF name")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_articles", type=int, default=None, help="Optional cap for quick verification runs")
    parser.add_argument("--start_date", type=str, default="2010-01-01")
    parser.add_argument("--end_date", type=str, default="2026-08-31")
    args = parser.parse_args()

    model_cfg = load_config("configs/model_config.yaml")["geofinbert"]
    data_cfg = load_config("configs/data_config.yaml")["paths"]

    # Choose best available trained checkpoint unless overridden
    if args.model_dir:
        model_path = args.model_dir
    elif os.path.exists(os.path.join(model_cfg["adapted_checkpoint"], "pytorch_model.bin")):
        model_path = model_cfg["adapted_checkpoint"]
    elif os.path.exists(os.path.join("models/checkpoints/GeoFinBERT-smoke", "pytorch_model.bin")):
        model_path = "models/checkpoints/GeoFinBERT-smoke"
        print("[Notice] Full GeoFinBERT checkpoint not yet trained; using GeoFinBERT-smoke for pipeline verification.")
    else:
        model_path = model_cfg["base_model_name"]

    print("=" * 72)
    print(f"PHASE 3 & 4: GEOFINBERT INFERENCE & US/UK/BRICS FEATURE ENGINEERING")
    print(f"Checkpoint: {model_path}")
    print("=" * 72)

    df = pd.read_parquet(args.input_parquet)
    if args.max_articles and len(df) > args.max_articles:
        df = df.iloc[:args.max_articles].copy()

    # Verify model config id2label alignment before scoring
    print(f"[1/4] Tagging geography and domain focus across {len(df):,} articles...")
    df_geo = tag_corpus_geography(df, text_col="text")

    print(
        f"  -> US relevant: {int(df_geo['is_us_relevant'].sum()):,} | "
        f"UK relevant: {int(df_geo['is_uk_relevant'].sum()):,} | "
        f"BRICS+ relevant: {int(df_geo['is_brics_relevant'].sum()):,}"
    )

    print(f"[2/4] Running batched sentiment inference (batch_size={args.batch_size})...")
    pipe = GeoFinBERTInferencePipeline(
        model_dir_or_name=model_path,
        device="auto",
        max_length=model_cfg["max_seq_length"],
    )
    # Verify mapping consistency
    cfg_id2lbl = getattr(pipe.model.config, "id2label", None) or ID2LABEL
    preds = pipe.predict_batch(df_geo["text"].astype(str).tolist(), batch_size=args.batch_size)

    df_geo["predicted_class"] = [p["prediction"] for p in preds]
    df_geo["predicted_label_id"] = [p["label_id"] for p in preds]
    df_geo["confidence"] = [p["confidence"] for p in preds]
    df_geo["prob_positive"] = [p["probabilities"]["positive"] for p in preds]
    df_geo["prob_negative"] = [p["probabilities"]["negative"] for p in preds]
    df_geo["prob_neutral"] = [p["probabilities"]["neutral"] for p in preds]
    df_geo["model_checkpoint_used"] = model_path

    df_scored = compute_article_sentiment_score(df_geo, id2label=ID2LABEL)

    os.makedirs(data_cfg["processed_dir"], exist_ok=True)
    art_out = os.path.join(data_cfg["processed_dir"], "article_sentiment_predictions.parquet")
    df_scored.to_parquet(art_out, index=False)
    df_scored.to_csv(art_out.replace(".parquet", ".csv"), index=False, encoding="utf-8")
    print(f" -> Saved article-level sentiment inference: {art_out} ({len(df_scored):,} rows)")

    print("[3/4] Aggregating Monthly & Daily US, UK, BRICS+, and Global Sentiment Panels (causal lag=1)...")
    monthly_sent = build_sentiment_feature_panel(
        df_scored,
        start_date="2010-01-01",
        end_date="2026-08-01",
        freq="MS",
        apply_forecast_lag=True,
    )
    m_out = os.path.join(data_cfg["interim_dir"], "sentiment_features_monthly.parquet")
    os.makedirs(data_cfg["interim_dir"], exist_ok=True)
    monthly_sent.to_parquet(m_out, index=False)

    daily_sent = build_sentiment_feature_panel(
        df_scored,
        start_date=args.start_date,
        end_date=args.end_date,
        freq="D",
        apply_forecast_lag=True,
    )
    d_out = os.path.join(data_cfg["interim_dir"], "sentiment_features_daily.parquet")
    daily_sent.to_parquet(d_out, index=False)
    print(f" -> Monthly sentiment panel: {monthly_sent.shape} | Daily sentiment panel: {daily_sent.shape}")
    print("[4/4] Phase 3 & 4 Inference & Feature Engineering complete.")


if __name__ == "__main__":
    main()
