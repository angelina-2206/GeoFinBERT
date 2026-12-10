# GeoFinBERT: Adapting FinBERT for Geopolitical & Energy-Market Sentiment Analysis

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-4.36+-yellow.svg)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An academic machine-learning research framework that adapts **ProsusAI/FinBERT** to real-world historical news in energy markets and geopolitical conflict zones spanning **2000 to 11 November 2026**.

---

## 1. Research Overview & Core Contributions

Generic financial language models (such as original FinBERT) are trained predominantly on corporate 10-K filings, earnings call transcripts, and equity press releases. Consequently, they struggle with specialized geopolitical risk vocabulary, sovereign sanctions, and strategic commodity market drivers:
- **Oil & Crude Markets**: Brent, WTI, OPEC+ output quotas, SPR releases, refining crack spreads, maritime tanker seizures.
- **Gold & Bullion Markets**: Central bank bullion reserves, sovereign safe-haven flows, inflation hedging, de-dollarization.
- **US–Iran Relations**: JCPOA nuclear diplomacy, IRGC sanctions, secondary export restrictions, Persian Gulf confrontations.
- **Middle Eastern Geopolitical Events**: Strait of Hormuz naval security, Red Sea shipping attacks, regional proxy conflicts.

**GeoFinBERT** resolves this domain gap via a rigorous two-stage academic architecture:
1. **Stage 1 (Domain-Adaptive Pretraining - DAPT)**: Transfers FinBERT's financial BERT encoder into a Masked Language Modeling (`BertForMaskedLM`) architecture, pretraining on genuine, unlabelled historical news spanning 2000–2026 while preserving the original tokenizer.
2. **Stage 2 (Human-Supervised Sentiment Fine-Tuning)**: Fine-tunes on strictly human-annotated sentiment articles (`positive: 0`, `negative: 1`, `neutral: 2`) using balanced inverse-frequency class-weighted loss and leak-free chronological partitioning.

```
                  ProsusAI/FinBERT (Corporate Financial Domain)
                                       │
                                       ▼
        ┌─────────────────────────────────────────────────────────────┐
        │  STAGE 1: DOMAIN-ADAPTIVE PRETRAINING (DAPT)                │
        │  • Architecture: BertForMaskedLM                            │
        │  • Objective: Masked Language Modeling (15% dynamic mask)   │
        │  • Corpus: 14,486 genuine unlabelled articles (2000–2026)   │
        │  • Output: GeoFinBERT-DAPT Checkpoint                       │
        └──────────────────────────────┬──────────────────────────────┘
                                       │
                                       ▼
        ┌─────────────────────────────────────────────────────────────┐
        │  STAGE 2: HUMAN-SUPERVISED SENTIMENT FINE-TUNING            │
        │  • Architecture: BertForSequenceClassification (3 classes)  │
        │  • Loss: Balanced Class-Weighted Cross-Entropy Loss         │
        │  • Splits: Strictly Chronological (Train 70%, Val 15%, Test)│
        │  • Ground Truth: 6,809 independently human-labeled articles │
        └──────────────────────────────┬──────────────────────────────┘
                                       │
                       ┌───────────────┴───────────────┐
                       ▼                               ▼
             FinBERT (Baseline)             GeoFinBERT (Champion)
                       │                               │
                       └───────────────┬───────────────┘
                                       │
                                       ▼
                Identical Chronological Test Set Evaluation
```

---

## 2. Strict Academic Data Integrity Principles

The GeoFinBERT research pipeline enforces strict empirical data integrity rules:
1. **Zero Synthetic Articles**: Absolutely no synthetic text, no LLM-generated articles, and no simulated news.
2. **Zero Model-Generated Ground Truth**: Model predictions or pseudo-labels are never used as human ground truth.
3. **Provenance Preservation**: Canonical source URLs, publication timestamps, and accredited news publishers (ForexLive, MarketWatch, Benzinga, ZeroHedge, OilPrice, Economic Times, MoneyControl, Reuters) are preserved.
4. **Syndication Deduplication**: Removed exact duplicate content hashes and near-duplicate wire syndication stories ($O(N)$ prefix signature deduplication).
5. **Zero Lookahead Leakage**: Partitions are partitioned strictly chronologically:
   $$\max(\text{Train Date}) \le \min(\text{Val Date}) \le \max(\text{Val Date}) \le \min(\text{Test Date})$$
   Cross-partition duplicate text exclusion guarantees zero information leakage.

---

## 3. Repository Structure

```
.
├── configs/
│   ├── config.yaml                          # Core GeoFinBERT NLP config
│   ├── data_config.yaml                     # Layer A/B/C coverage, FRED & zip data config
│   ├── model_config.yaml                    # GeoFinBERT & PyTorch GPR-LSTM hyperparameters
│   └── experiment_config.yaml               # Chronological splits, ablations & crisis periods
├── data/
│   ├── raw/                                 # Extracted raw zip archives & FRED/Yahoo cache
│   ├── interim/                             # Cleaned daily & monthly intermediate tables
│   ├── processed/                           # Unified US/UK, 11 BRICS+ panel & news parquets/CSVs
│   ├── splits/                              # Strict chronological DAPT & Sentiment splits
│   └── metadata/                            # Variable provenance & transformation registry
├── models/
│   └── checkpoints/                         # Saved Transformer & GPR-LSTM weights & logs
├── notebooks/
│   ├── 01_data_audit.ipynb                  # Archive extraction, external collection & coverage audit
│   ├── 02_geofinbert_training.ipynb         # Stage 1 DAPT & Stage 2 Fine-Tuning on Colab GPU
│   ├── 03_sentiment_inference.ipynb         # US/UK/BRICS geography tagging & P(Pos)-P(Neg) scoring
│   ├── 04_feature_engineering.ipynb         # Lagged sentiment features & unified dataset build
│   ├── 05_gpr_lstm_training.ipynb           # Oil & Gold Return/Volatility PyTorch GPR-LSTM
│   ├── 06_ablation_study.ipynb              # Models A-E, US vs UK sentiment & 11 BRICS+ panels
│   └── 07_model_evaluation.ipynb            # DM, Clark-West, MCS, Crisis vs Normal & final report
├── reports/
│   ├── dataset_statistics.md                # News corpus statistics (2000-2026)
│   ├── model_comparison_report.md           # Baseline FinBERT vs GeoFinBERT comparison
│   ├── data_coverage/                       # Phase 1 audit & 11 BRICS+ / US-UK coverage reports
│   ├── evaluation/                          # Ablations, benchmarks, statistical tests & final report
│   └── figures/                             # Publication comparison plots
├── scripts/
│   ├── collect_data.py                      # Extract archives, fetch FRED/GPR/Yahoo & audit coverage
│   ├── prepare_data.py                      # Prepare GeoFinBERT DAPT & Sentiment splits
│   ├── train_dapt.py                        # Stage 1 DAPT MLM training engine
│   ├── train_classifier.py                  # Stage 2 Sentiment classifier training engine
│   ├── run_inference.py                     # US/UK/BRICS geography tagging & sentiment inference
│   ├── build_dataset.py                     # Assemble unified US/UK (daily/monthly) & BRICS+ panels
│   ├── train_lstm.py                        # Models A-E, benchmarks (ARIMA/ARIMAX/GARCH/XGB), DM/CW/MCS
│   ├── generate_research_report.py          # Render evaluation charts & final research report
│   └── run_smoke_test.py                    # Local CPU end-to-end GeoFinBERT smoke verification
├── src/
│   └── geofinbert/
│       ├── config.py / utils.py / inference.py
│       ├── data/                            # fetcher, preprocessor, archive_loader, external_collector, unified_builder
│       ├── models/                          # dapt, classifier
│       ├── training/                        # trainer_dapt, trainer_classifier
│       ├── sentiment/                       # geography, annotation (Cohen's kappa), feature_engineering
│       ├── forecasting/                     # lstm_model, benchmarks
│       └── evaluation/                      # metrics, forecast_metrics (DM, CW, MCS, crisis)
├── tests/
│   └── test_pipeline.py                     # Unit tests for leakage, sentiment, LSTM & statistical tests
├── macro_economicdata.zip                   # Primary BRICS+ FX, interest rates, inflation, DXY, EPU, EMV
├── primarayVardatan1.zip                    # Primary BRICS+ & US/UK Gold, Oil, GPR/GPRT/GPRA archives
├── requirements.txt                         # Pinned library dependencies
├── setup.py                                 # Package setup script (pip install -e .)
└── README.md
```

---

## 4. Google Colab GPU Execution Guide

For full GPU training runs (T4, V100, or A100), clone directly into a Colab session:

1. **Clone & Install in Google Colab Cell 1**:
   ```python
   !git clone https://github.com/angelina-2206/GeoFinBERT.git
   %cd GeoFinBERT
   !pip install -q -r requirements.txt
   !pip install -q -e .
   ```
2. **Execute the End-to-End Pipeline in One Session** (or run `notebooks/01_data_audit.ipynb` through `07_model_evaluation.ipynb` sequentially):
   ```python
   !python scripts/collect_data.py
   !python scripts/prepare_data.py
   !python scripts/train_dapt.py
   !python scripts/train_classifier.py --model_type both
   !python scripts/evaluate_models.py
   !python scripts/run_inference.py
   !python scripts/build_dataset.py
   !python scripts/train_lstm.py --mode both
   !python scripts/train_lstm.py --mode brics
   !python scripts/generate_research_report.py
   ```

---

## 5. Local Command-Line Execution (CLI)

The complete pipeline can also be run via modular command-line scripts:

### Step 1: Install Package in Editable Mode
```bash
pip install -r requirements.txt
pip install -e .
```

### Step 2: Run End-to-End Real-Data Smoke Test
Verifies dataset integrity, chronological partitioning, DAPT MLM step, class-weighted fine-tuning, and inference on CPU:
```bash
python scripts/run_smoke_test.py
```

### Step 3: Ingest & Partition the Complete Corpus
```bash
python scripts/prepare_data.py
```

### Step 4: Run Stage 1 Domain-Adaptive Pretraining
```bash
python scripts/train_dapt.py --epochs 3 --batch_size 16
```

### Step 5: Run Stage 2 Supervised Fine-Tuning
Trains baseline FinBERT and GeoFinBERT on the exact same chronological partitions:
```bash
python scripts/train_classifier.py --model_type both --epochs 4 --batch_size 16
```

### Step 6: Evaluate & Generate Academic Comparison Report
```bash
python scripts/evaluate_models.py
```

---

## 6. Live Inference API

Use `GeoFinBERTInferencePipeline` in your Python applications or algorithmic pipelines:

```python
from geofinbert.inference import GeoFinBERTInferencePipeline

pipeline = GeoFinBERTInferencePipeline("models/checkpoints/GeoFinBERT")

headline = "Crude oil rallies as US sanctions on Iranian petroleum exports tighten Persian Gulf supply."
result = pipeline.predict(headline)

print("Headline:", result["text"])
print("Sentiment:", result["prediction"])        # 'positive', 'negative', or 'neutral'
print(f"Confidence: {result['confidence']:.2%}")
print("Class Probabilities:", result["probabilities"])
```

---

## 7. Dataset Summary & Provenance

| Metric / Dimension | Stage 1 (DAPT Unlabeled) | Stage 2 (Supervised Labeled) |
| :--- | :---: | :---: |
| **Total Retained Articles** | **14,486** | **6,809** |
| **Time Period** | 2000-02-15 to 2026-08-26 | 2000-02-15 to 2019-02-01 |
| **Duplicate Wire Stories Removed** | 1,800 duplicates | 7 duplicates |
| **Gold / Bullion Articles** | 8,549 (59.02%) | 6,768 (99.40%) |
| **US–Iran Relations Articles** | 4,031 (27.83%) | Present in commodity corpus |
| **Oil & Crude Market Articles** | 1,588 (10.96%) | 41 |
| **Middle East Geopolitics Articles** | 318 (2.20%) | Present in regional wire coverage |
| **Sentiment Label Distribution** | N/A (Self-supervised MLM) | Pos: 51.12%, Neg: 44.19%, Neu: 4.68% |
| **Class Weighting Applied** | N/A | Balanced Inverse Frequency ($w_c = \frac{N}{K \cdot N_c}$) |

Detailed annual breakdowns and source distributions are documented in [reports/dataset_statistics.md](reports/dataset_statistics.md).

---

## 8. Integrated GeoFinBERT + GPR-LSTM Forecasting Framework (US/UK Primary + 11 BRICS+)

This repository extends GeoFinBERT into a complete, strictly causal multi-stage econometric and deep-learning forecasting pipeline studying how **geopolitical risk (`GPR`, `GPRT`, `GPRA`), GeoFinBERT news sentiment (`US` and `UK` primary streams + international news), macroeconomic fundamentals (`inflation`, `FX`, `interest rates`, `sovereign spreads`), and global indicators (`VIX`, `DXY`, `EPU`)** drive **Oil and Gold returns & realized volatility**.

### Geographical Layer Architecture
- **Layer A (Primary Focus — United States & United Kingdom)**: Dedicated country-level US and UK GeoFinBERT sentiment time series (`Sentiment Score = P(Positive) - P(Negative)`), `GPRC_USA`, `GPRC_GBR`, US/UK EPU, CPI inflation, policy interest rates, GBP/USD exchange rates, US corporate/sovereign spreads, and daily/monthly Oil & Gold markets.
- **Layer B (International Scope — 11 BRICS+ Economies)**: Full retention and country-wise analysis across `Brazil, Russia, India, China, South Africa, Egypt, Ethiopia, Iran, Saudi Arabia, UAE, Indonesia`.
- **Layer C (Global Financial Indicators)**: `VIXCLS`, `EMVOVERALLEMV`, `DXY`, `DTWEXBGS`, `GEPU`, `GPRT`, and `GPRA` distinguished from country-specific observations.

### Integrated End-to-End Execution Pipeline
```bash
# Phase 1-2: Audit data, collect FRED/Iacoviello/Yahoo series & build integrated D_{i,t} + G_t datasets
python scripts/collect_macro_data.py
python scripts/build_integrated_dataset.py

# Phase 3: Descriptive stats, ADF/PP/KPSS unit-root suite & Country/Panel/VARX econometrics
python scripts/run_adf_tests.py
python scripts/run_country_regressions.py

# Phase 4-5: GeoFinBERT DAPT + Fine-Tuning + Full Inference + US/UK/BRICS Sentiment Features (GPU for full run)
python scripts/train_geofinbert.py --stage both
python scripts/run_finbert_inference.py
python scripts/build_sentiment_features.py
python scripts/build_integrated_dataset.py

# Phase 6-11: Controlled 5-Model Ablation, GARCH/EGARCH/GJR-GARCH/HAR-RV/XGBoost/Transformer & Final Paper Outputs
python scripts/run_ablation.py --seq_len 12 --hidden_dim 64 --max_epochs 100
python scripts/train_lstm.py --mode brics
python scripts/generate_report.py
```

### Google Colab Execution Order (18 Modular Notebooks)
Execute sequentially in Google Colab with Google Drive mounted (`/content/drive/MyDrive/GeoFinBERT`):
1. `notebooks/00_environment_setup.ipynb` -> `01_repository_and_data_audit.ipynb` -> `02_macro_data_collection.ipynb`
2. `notebooks/03_descriptive_and_adf_analysis.ipynb` -> `04_country_wise_econometrics.ipynb`
3. **GPU Recommended**: `05_geofinbert_dapt.ipynb` -> `06_geofinbert_supervised_finetuning.ipynb` -> `07_finbert_sentiment_inference.ipynb`
4. `08_us_uk_sentiment_analysis.ipynb` -> `09_country_targeted_sentiment.ipynb` -> `10_sentiment_determinants_and_mediation.ipynb` -> `11_integrated_dataset.ipynb`
5. `12_gold_gpr_lstm.ipynb` -> `13_oil_gpr_lstm.ipynb` -> `14_ablation_and_benchmarking.ipynb` -> `15_feature_importance.ipynb` -> `16_crisis_and_safe_haven_analysis.ipynb` -> `17_final_research_results.ipynb`

### Automated Verification Suite (15 Tests)
```bash
python -m pytest tests/ -v
```

---

## 9. Academic Citation

```bibtex
@article{geofinbert2026,
  title={GeoFinBERT: Adapting Financial BERT for Geopolitical Conflict and Energy Market Dynamics},
  author={Academic Machine Learning Research Team},
  year={2026},
  journal={Working Paper in Computational Financial Economics}
}
```

