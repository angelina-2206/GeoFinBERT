"""CLI Article-Level GeoFinBERT Inference Script (Part 7 & Draft.pdf Sec 5.5.3)."""

import argparse
import os
import pandas as pd

from geofinbert.sentiment.inference import score_news_corpus


def main():
    parser = argparse.ArgumentParser(description="Run GeoFinBERT Article Sentiment Inference")
    parser.add_argument("--input_parquet", type=str, default="data/processed/unlabeled_dapt_corpus.parquet")
    parser.add_argument("--model_dir", type=str, default="models/checkpoints/GeoFinBERT")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_articles", type=int, default=None)
    args = parser.parse_args()

    os.makedirs("data/sentiment", exist_ok=True)
    df = pd.read_parquet(args.input_parquet)
    scored = score_news_corpus(df, model_path=args.model_dir, batch_size=args.batch_size, max_articles=args.max_articles)

    out_p = "data/sentiment/article_level_sentiment.parquet"
    scored.to_parquet(out_p, index=False)
    scored.to_csv(out_p.replace(".parquet", ".csv"), index=False, encoding="utf-8")
    # Keep processed alias synced
    scored.to_parquet("data/processed/article_sentiment_predictions.parquet", index=False)
    print(f"[Inference] Saved {len(scored):,} article scores -> {out_p}")


if __name__ == "__main__":
    main()
