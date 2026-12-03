"""
Generate all 7 modular, Colab-ready, GPU-aware Google Colab notebooks for the
integrated GeoFinBERT + GPR-LSTM research pipeline (Phase 11):
  - 01_data_audit.ipynb
  - 02_geofinbert_training.ipynb
  - 03_sentiment_inference.ipynb
  - 04_feature_engineering.ipynb
  - 05_gpr_lstm_training.ipynb
  - 06_ablation_study.ipynb
  - 07_model_evaluation.ipynb
"""

import json
import os
from pathlib import Path
from typing import Dict, List


COLAB_SETUP_CELL = """# Colab & Local Environment Setup
import os, sys

try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    if not os.path.exists("GeoFinBERT") and not os.path.exists("configs/data_config.yaml"):
        !git clone https://github.com/angelina-2206/GeoFinBERT.git
        %cd GeoFinBERT
    !pip install -q -r requirements.txt
    !pip install -q -e .

import torch
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Device:", torch.cuda.get_device_name(0))
"""


def _nb_struct(cells: List[Dict]) -> Dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _md(text: str) -> Dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _code(text: str) -> Dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


def build_notebooks(out_dir: str = "notebooks"):
    os.makedirs(out_dir, exist_ok=True)

    specs = {
        "01_data_audit.ipynb": [
            _md("# 01. Data Audit, Archive Extraction & Country Coverage\nInspects `primarayVardatan1.zip`, `macro_economicdata.zip`, collects FRED/Iacoviello/Yahoo external series, and generates 11 BRICS+ & US/UK coverage reports."),
            _code(COLAB_SETUP_CELL),
            _code("!python scripts/collect_data.py\nimport pandas as pd\ncov = pd.read_csv('reports/data_coverage/country_coverage_matrix.csv')\ndisplay(cov)"),
            _code("with open('reports/data_coverage/data_coverage_report.md') as f:\n    print(f.read())"),
        ],
        "02_geofinbert_training.ipynb": [
            _md("# 02. GeoFinBERT Stage 1 (DAPT) & Stage 2 (Human-Supervised Fine-Tuning)\nRuns domain-adaptive MLM pretraining (`GeoFinBERT-DAPT`) and class-weighted sentiment fine-tuning (`FinBERT-Baseline` vs `GeoFinBERT`) on Google Colab GPU."),
            _code(COLAB_SETUP_CELL),
            _code("!python scripts/prepare_data.py\n!python scripts/train_dapt.py"),
            _code("!python scripts/train_classifier.py --model_type both\n!python scripts/evaluate_models.py"),
        ],
        "03_sentiment_inference.ipynb": [
            _md("# 03. Geographic News Tagging & GeoFinBERT Sentiment Inference\nTags US, UK, and BRICS+ provenance (`pub_country`, `discussed_country`, `event_region`, `commodity_focus`) and computes `Sentiment Score = P(Positive) - P(Negative)`."),
            _code(COLAB_SETUP_CELL),
            _code("!python scripts/run_inference.py\nimport pandas as pd\ndf = pd.read_parquet('data/processed/article_sentiment_predictions.parquet')\nprint('Total scored:', len(df))\nprint(df[['pub_country','discussed_country','predicted_class','sentiment_score']].head(10))"),
        ],
        "04_feature_engineering.ipynb": [
            _md("# 04. Sentiment Feature Engineering & Unified Dataset Construction\nBuilds lagged daily & monthly US, UK, BRICS+, and Global datasets preserving zero-news vs neutral distinction and causal scalers."),
            _code(COLAB_SETUP_CELL),
            _code("!python scripts/build_dataset.py\nimport pandas as pd\nusuk = pd.read_parquet('data/processed/unified_us_uk_monthly.parquet')\nbrics = pd.read_parquet('data/processed/unified_brics_panel_monthly.parquet')\nprint('US/UK Monthly:', usuk.shape, '| BRICS+ Panel:', brics.shape)"),
        ],
        "05_gpr_lstm_training.ipynb": [
            _md("# 05. Multivariate GPR-LSTM Training (Oil & Gold Returns and Realized Volatility)\nTrains 2-layer PyTorch LSTM forecasters with chronological train/val/test partitions (<=2018, 2019-2022, 2023-2026)."),
            _code(COLAB_SETUP_CELL),
            _code("!python scripts/train_lstm.py --mode monthly --max_epochs 100"),
            _code("!python scripts/train_lstm.py --mode daily --max_epochs 100"),
        ],
        "06_ablation_study.ipynb": [
            _md("# 06. Progressive Ablation Study (Models A–E) & Geographical Comparisons\nCompares Commodity Base, GPR, US/UK/International Sentiment, Main GPR-LSTM, Extended GPR-LSTM, and 11 BRICS+ cross-country panels."),
            _code(COLAB_SETUP_CELL),
            _code("!python scripts/train_lstm.py --mode brics --max_epochs 80"),
            _code("import pandas as pd\ndf_m = pd.read_csv('reports/evaluation/monthly/ablation_and_benchmark_metrics.csv')\ndisplay(df_m.sort_values(['commodity', 'task', 'rmse']))\ndf_b = pd.read_csv('reports/evaluation/brics_cross_country/brics_cross_country_results.csv')\ndisplay(df_b)"),
        ],
        "07_model_evaluation.ipynb": [
            _md("# 07. Statistical Significance Testing, Crisis Analysis & Final Report\nInspects Diebold-Mariano, Clark-West, Model Confidence Set, Crisis vs Normal period metrics, and publication figures/tables."),
            _code(COLAB_SETUP_CELL),
            _code("!python scripts/generate_research_report.py\nimport pandas as pd\ndisplay(pd.read_csv('reports/evaluation/monthly/statistical_tests.csv'))\ndisplay(pd.read_csv('reports/evaluation/monthly/crisis_vs_normal_metrics.csv'))"),
        ],
    }

    for fname, cells in specs.items():
        path = Path(out_dir) / fname
        path.write_text(json.dumps(_nb_struct(cells), indent=2), encoding="utf-8")
        print(f"Generated notebook: {path}")


if __name__ == "__main__":
    build_notebooks()
