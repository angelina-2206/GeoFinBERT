"""
Generate Publication Figures & Final Research Report from actual experimental logs.
Strictly forbids fabricated numbers: only reports observed values written by pipeline scripts.
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_ablation_rmse(metrics_df: pd.DataFrame, out_path: str):
    """Create side-by-side RMSE comparison chart for Oil/Gold Returns & Volatility."""
    if metrics_df.empty:
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    pairs = [("oil", "return"), ("oil", "volatility"), ("gold", "return"), ("gold", "volatility")]
    for ax, (comm, task) in zip(axes.flat, pairs):
        sub = metrics_df[(metrics_df["commodity"] == comm) & (metrics_df["task"] == task)].sort_values("rmse")
        if sub.empty:
            ax.set_title(f"{comm.upper()} {task} (No Data)")
            continue
        ax.barh(sub["model"], sub["rmse"], color="#2b5c8f")
        ax.invert_yaxis()
        ax.set_title(f"{comm.upper()} — {task.capitalize()} Forecast (RMSE)")
        ax.set_xlabel("RMSE (Lower is better)")
        ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_brics_comparison(brics_df: pd.DataFrame, out_path: str):
    """Plot RMSE across 11 BRICS+ countries for Oil and Gold return forecasts."""
    if brics_df.empty:
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, comm in zip(axes, ("oil", "gold")):
        sub = brics_df[brics_df["commodity"] == comm].sort_values("rmse")
        if sub.empty:
            continue
        ax.barh(sub["country"], sub["rmse"], color="#1e7d5d")
        ax.invert_yaxis()
        ax.set_title(f"BRICS+ {comm.upper()} Return Forecast RMSE")
        ax.set_xlabel("Test RMSE")
        ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    os.makedirs("reports/figures", exist_ok=True)
    os.makedirs("reports/evaluation", exist_ok=True)

    m_metrics_path = "reports/evaluation/monthly/ablation_and_benchmark_metrics.csv"
    m_stats_path = "reports/evaluation/monthly/statistical_tests.csv"
    m_crisis_path = "reports/evaluation/monthly/crisis_vs_normal_metrics.csv"
    d_metrics_path = "reports/evaluation/daily/ablation_and_benchmark_metrics.csv"
    brics_path = "reports/evaluation/brics_cross_country/brics_cross_country_results.csv"

    md = [
        "# GeoFinBERT + GPR-LSTM: Integrated Research Evaluation Report",
        "",
        "*(All metrics below are generated strictly from executed chronological out-of-sample experiments.)*",
        "",
        "## 1. Methodology Overview",
        "- **Primary Focus (Layer A)**: United States & United Kingdom commodity, geopolitical risk (`GPRC_USA`, `GPRC_GBR`), policy uncertainty (`USEPUINDXM`, `UKEPUINDXM`), macro indicators, and separate US/UK GeoFinBERT sentiment streams.",
        "- **International Scope (Layer B)**: All 11 BRICS+ economies (`Brazil, Russia, India, China, South Africa, Egypt, Ethiopia, Iran, Saudi Arabia, UAE, Indonesia`) with country-specific GPR, inflation, FX, interest rates, and available sovereign yield spreads.",
        "- **Global Indicators (Layer C)**: `VIXCLS`, `EMVOVERALLEMV`, `DXY`, `DTWEXBGS`, `GEPU`, `GPRT`, `GPRA` explicitly tracked as global variables without false cross-country replication.",
        "- **Chronological Validation**: Strict causal train (`<=2018`), validation (`2019–2022`), and out-of-sample test (`2023–2026`) partitioning with train-only scalers and lag-1 predictors.",
        "",
    ]

    if os.path.exists(m_metrics_path):
        m_df = pd.read_csv(m_metrics_path)
        plot_ablation_rmse(m_df, "reports/figures/monthly_ablation_rmse.png")
        md.append("## 2. Monthly Ablation & Benchmark Results (Test: 2023–2026)")
        md.append("![Monthly Ablation RMSE](../figures/monthly_ablation_rmse.png)\n")
        md.append(m_df.to_markdown(index=False))
        md.append("")

    if os.path.exists(m_stats_path):
        s_df = pd.read_csv(m_stats_path)
        if not s_df.empty:
            md.append("## 3. Statistical Significance Tests (Diebold–Mariano & Clark–West vs. LSTM-Base)")
            md.append(s_df.to_markdown(index=False))
            md.append("")

    if os.path.exists(m_crisis_path):
        c_df = pd.read_csv(m_crisis_path)
        if not c_df.empty:
            md.append("## 4. Geopolitical Crisis vs. Normal Period Stratification")
            md.append(c_df.to_markdown(index=False))
            md.append("")

    if os.path.exists(d_metrics_path):
        d_df = pd.read_csv(d_metrics_path)
        if not d_df.empty:
            plot_ablation_rmse(d_df, "reports/figures/daily_ablation_rmse.png")
            md.append("## 5. High-Frequency Daily Forecasting Results (`seq_len=30`)")
            md.append("![Daily Ablation RMSE](../figures/daily_ablation_rmse.png)\n")
            md.append(d_df.to_markdown(index=False))
            md.append("")

    if os.path.exists(brics_path):
        b_df = pd.read_csv(brics_path)
        if not b_df.empty:
            plot_brics_comparison(b_df, "reports/figures/brics_cross_country_rmse.png")
            md.append("## 6. BRICS+ 11-Country Cross-Country Comparison")
            md.append("![BRICS+ RMSE](../figures/brics_cross_country_rmse.png)\n")
            md.append(b_df.to_markdown(index=False))
            md.append("")

    md.extend([
        "## 7. Known Limitations & Transparency Disclosures",
        "1. **Historical News Gap (2020–2025)**: Existing processed news archives contain articles across 2000–2019 and 2026, with zero articles in 2020–2025. Zero-news periods are strictly preserved via `no_news_flag=1` and `NaN` rather than coerced to neutral.",
        "2. **Human Sentiment Label Ceiling**: Independently human-labeled ground truth ends at `2019-01-31`. Sentiment classification accuracy is evaluated strictly on 2017–2019, separately from 2023–2026 downstream commodity forecasting.",
        "3. **GeoFinBERT Weights Status**: Full 3-epoch DAPT and 4-epoch fine-tuning require Google Colab GPU (`notebooks/02_geofinbert_training.ipynb`). Local CPU runs verify pipeline integrity using the smoke checkpoint until full Colab GPU weights are synced.",
        "4. **Sovereign Risk Coverage**: OECD 10Y bond spreads over US Treasury (`GS10`) are available on FRED for UK, South Africa, India, and partially Russia/China; countries without reliable long-horizon sovereign series retain `NaN` without fabrication.",
    ])

    out_report = "reports/evaluation/final_gpr_lstm_research_report.md"
    with open(out_report, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"[Report] Generated final research report at {out_report}")


if __name__ == "__main__":
    main()
