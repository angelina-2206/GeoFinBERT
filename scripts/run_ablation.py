"""CLI Complete 5-Model Ablation, Econometric/ML Benchmarks & Statistical Test Runner (Part 9)."""

import argparse
import os
import pandas as pd

from geofinbert.config import load_config
from geofinbert.forecasting.ablation import run_complete_global_ablation_and_benchmarks


def main():
    parser = argparse.ArgumentParser(description="Run Complete GPR-LSTM Ablations & Benchmarks")
    parser.add_argument("--seq_len", type=int, default=12, help="Sequence length in months (initial=30, conservative=12)")
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--max_epochs", type=int, default=80)
    args = parser.parse_args()

    exp_cfg = load_config("configs/experiment_config.yaml")
    g_df = pd.read_parquet("data/processed/global_commodity_monthly.parquet")

    res = run_complete_global_ablation_and_benchmarks(
        global_df=g_df,
        splits=exp_cfg["chronological_splits"],
        seq_len=args.seq_len,
        hidden_dim=args.hidden_dim,
        max_epochs=args.max_epochs,
        out_dir="reports/ablation",
        seed=exp_cfg["seed"],
    )
    print(f"[Ablation] Saved {len(res['metrics'])} model-task rows -> reports/ablation/ablation_benchmark_metrics.csv")


if __name__ == "__main__":
    main()
