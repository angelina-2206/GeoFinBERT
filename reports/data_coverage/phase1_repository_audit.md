# Phase 1: Repository & Dataset Audit Report (GeoFinBERT + GPR-LSTM)

**Audit Date**: 2026-12-03  
**Repository**: `https://github.com/angelina-2206/GeoFinBERT`  
**Workspace**: `e:\Finance Research paper`

---

## 1. Existing Repository Components

### Reusable Code (`src/geofinbert/` & `scripts/`)
- **`src/geofinbert/config.py`**: YAML configuration loader (`configs/config.yaml`).
- **`src/geofinbert/utils.py`**: Deterministic seed setting (`set_seed`) and CUDA/CPU diagnostics (`get_device_info`).
- **`src/geofinbert/data/fetcher.py`**: Downloads and standardizes real historical news corpora (`venkatreddyc/crude-oil-and-petroleum-market-news-dataset`, `newsdata01/Global-Energy-and-Oil-Market-News-Dataset`, `SaguaroCapital/sentiment-analysis-in-commodity-market-gold`, `cyrilzhang/financial_phrasebank_split`).
- **`src/geofinbert/data/preprocessor.py`**: NFKC/HTML text cleaning (`clean_text`), O(N) exact SHA-256 + title + 15-word prefix wire-syndication deduplication (`deduplicate_corpus`), schema validation (`validate_schema_and_integrity`), and zero-leakage chronological splitting (`create_chronological_splits`).
- **`src/geofinbert/data/dataset.py`**: PyTorch `MLMTextDataset`, `get_mlm_collator`, and `SentimentClassificationDataset`.
- **`src/geofinbert/models/dapt.py`**: Stage 1 `BertForMaskedLM` architecture transferring `ProsusAI/finbert` encoder weights while preserving the tokenizer.
- **`src/geofinbert/models/classifier.py`**: Stage 2 `GeoFinBERTForSequenceClassification` (3-class classifier with persistent `class_weights` buffer for balanced inverse-frequency Cross-Entropy loss).
- **`src/geofinbert/training/trainer_dapt.py` & `trainer_classifier.py`**: AMP/FP16-aware training loops, gradient clipping, linear warmup, validation perplexity / Macro-F1 early stopping, and JSON training logs.
- **`src/geofinbert/evaluation/metrics.py`**: Accuracy, Macro F1, Weighted F1, per-class Precision/Recall/F1, and confusion matrix.
- **`src/geofinbert/inference.py`**: `GeoFinBERTInferencePipeline` supporting single and batched inference (`predict`, `predict_batch`).
- **CLI & UI**: `scripts/prepare_data.py`, `scripts/train_dapt.py`, `scripts/train_classifier.py`, `scripts/evaluate_models.py`, `scripts/run_smoke_test.py`, and `app.py` (Streamlit app).

### Sentiment Label Mapping Verification
Verified across `configs/config.yaml`, `src/geofinbert/data/fetcher.py`, `src/geofinbert/evaluation/metrics.py`, and `src/geofinbert/inference.py`:
- `0` -> `positive`
- `1` -> `negative`
- `2` -> `neutral`
- **Important Formula Verification**: Because `0 = positive` and `1 = negative`, the inference score formula `Sentiment Score = P(Positive) - P(Negative)` corresponds strictly to `probs[:, 0] - probs[:, 1]`. (Note: `ProsusAI/finbert` upstream uses `{0: positive, 1: negative, 2: neutral}`, which matches our codebase mapping; however, `cyrilzhang/financial_phrasebank_split` uses `{0: negative, 1: neutral, 2: positive}` and was explicitly remapped in `fetcher.py` line 282).

---

## 2. Model Status Audit

- **Production Trained Checkpoints**: **NOT YET TRAINED ON GPU**.
  - Existing directories in `models/checkpoints/` are **smoke-test artifacts only**:
    - `models/checkpoints/GeoFinBERT-DAPT-smoke` (1-epoch CPU slice)
    - `models/checkpoints/GeoFinBERT-smoke` (1-epoch CPU slice)
  - `models/prosus_finbert/model.safetensors` is `9,023,488` bytes (~9 MB), which is incomplete/invalid relative to a full BERT-base weight file (~438 MB) and must not be used as a full weight source.
  - **Code Bug Identified**: `scripts/train_dapt.py` (line 51) and `scripts/train_classifier.py` (line 43) currently hardcode `local_files_only=True`. On Google Colab, if `ProsusAI/finbert` is not already in the Hugging Face cache, `build_dapt_model` and `build_classifier_model` catch the exception and fall back to **random config initialization**! This must be fixed (`local_files_only=False` by default, with an explicit CLI flag and hard failure if pretrained baseline weights fail to load in production mode).
  - **Report Integrity Note**: `reports/model_comparison_report.md` currently contains illustrative/untrained numbers rather than verified Colab GPU outputs. It must be clearly marked or regenerated only from actual logged Colab runs (`FinBERT-Baseline` and `GeoFinBERT`).

---

## 3. Dataset Inventory & Data-Quality Audit

### A. Existing GeoFinBERT Text Corpora (`data/processed/` & `data/splits/`)
1. **`unlabeled_dapt_corpus.parquet` (`14,486` rows)**:
   - Schema: `article_id, title, text, date, url, source, topic` (0 nulls, 0 exact text duplicates).
   - Date range: `2000-02-15` to `2026-08-26`.
   - Topics: `gold_bullion_markets` (8,549), `us_iran_relations` (4,031), `oil_crude_markets` (1,588), `middle_east_geopolitics` (318).
   - **Critical Temporal Gap**: Zero articles between **2020 and 2025** (`2019: 17`, `2020–2025: 0`, `2026: 6,253`).
   - **Splits**: `dapt_train.parquet` (`12,313`, 2000-02-15 to 2026-08-01) and `dapt_val.parquet` (`2,173`, 2026-08-01 to 2026-08-26). Note that the split is heavily skewed such that almost all 2026-08 oil/Iran wire articles sit in `dapt_val`, while `dapt_train` has `4,000+` 2026 articles alongside 2000–2019 articles. For downstream forecasting without lookahead leakage, a strict temporal boundary (e.g., training/DAPT cutoff at `<= 2018-12-31` or walk-forward/split-consistent DAPT) must also be documented!
2. **`human_labeled_sentiment_corpus.parquet` (`6,809` rows)**:
   - Schema: `article_id, title, text, date, url, source, topic, label, label_name` (0 nulls, 0 exact duplicates).
   - Date range: `2000-02-15` to `2019-01-31`.
   - Labels: `0 (positive): 3,481` (51.1%), `1 (negative): 3,009` (44.2%), `2 (neutral): 319` (4.7%) -> heavily under-represented neutral class.
   - **Topic & Source Imbalance**: `99.40%` (`6,768` rows) are `gold_bullion_markets` (SaguaroCapital), and only `41` rows are `oil_crude_markets` (sourced from Financial PhraseBank, which `ProsusAI/finbert` was already trained on, and `fetcher.py` assigned synthetic linear `pd.date_range` timestamps `2008–2014` to those 41 rows!).
   - **Coverage Gap**: Zero human-labeled news from `2019-02` to `2026-11`. Therefore, **sentiment model evaluation** (2000–2019, excluding Financial PhraseBank for fair `FinBERT` baseline comparison) must be cleanly separated from **downstream forecasting evaluation** (2010–2026).

### B. Primary Commodity & GPR Archive (`primarayVardatan1.zip`)
Contains **11 BRICS+ countries** (`Brazil, Russia, India, China, South Africa, Egypt, Ethiopia, Iran, Saudi Arabia, UAE, Indonesia`) plus **`US&UK`** (`United States`, `United Kingdom`) at **monthly frequency (`MS`, 2010-01-01 to 2026-08-01/11-01)**:
1. **`gold&oilO.xlsx`**:
   - Sheet `BRICS` (2,203 rows): 10 countries have 200 months (`2010-01` to `2026-08`), `UAE` has 203 months (`2010-01` to `2026-11`). Zero nulls.
   - Sheet `US&UK` (400 rows): `United States` & `United Kingdom` (`2010-01` to `2026-08`, 200 months each). **6 missing `Oil_USD_per_barrel` (`NaN`)** for `2026-06`, `2026-07`, `2026-08` in both US and UK.
2. **`gold_and_oil_log_returns.xlsx`**:
   - Sheet `BRICS` (2,203 rows): Same countries/dates, EXCEPT **9 missing `Oil_USD_per_barrel`** (`China`, `India`, `Saudi Arabia` for `2026-06..2026-08`), causing `20` missing `Oil_Log_Return` and `11` missing `Gold_Log_Return` (initial month `2010-01` NaNs).
   - Sheet `US&UK` (400 rows): Same 6 missing `Oil_USD_per_barrel` (`2026-06..2026-08`).
3. **`gpr_index.xlsx`**:
   - Sheet `Sheet1` (202 rows, `2010 Jan` to `2026 Oct`, 0 nulls): Monthly country GPR indices for all 11 BRICS+ countries (`Brazil GPR`, `Russia GPR`, `Egypt GPR`, `Saudi Arabia GPR`, `South Africa GPR`, `China GPR`, `India GPR`, `Indonesia GPR`, `Ethiopia_GPR`, `UAE_GPR`, `Iran_GPR`).
   - Sheet `Sheet2` (200 rows, `2010-01-01` to `2026-08-01`): `THREATS_GPR_AI` (GPRT) and `ACTS_GPR_AI` (GPRA), plus 3 trailing empty `Unnamed` columns.
   - **Missing**: US & UK country-specific GPR series (`GPRC_USA`, `GPRC_GBR`) and global headline `GPR` (currently `GPRT` and `GPRA` are present in Sheet2, while country GPR is present only for BRICS+ in Sheet1).

### C. Macroeconomic & Global Financial Archive (`macro_economicdata.zip`)
All files are **monthly** (`2010-01` to `2026-08` unless noted):
1. **`BRICS_USD_Master_Flat.csv`** (2,167 rows): USD exchange rates for all 11 BRICS+ currencies.
   - **Data Quality Issue**: `Iran_IRR` has only **167 rows** (`33` missing months across `2014–2016`, plus end-date irregularity extending to `2026-12`!).
2. **`BRICS_Interest_Rates_Grids_Jan2010_Aug2026.xlsx`** (Sheet `All_11_BRICS_Flat`: 200 rows, 11 BRICS+ columns): Monthly policy/central bank interest rates, `2010 Jan` to `2026 Aug`, 0 nulls.
3. **`infaltionrealnf.xlsx`** (195 rows, `2009-01` to `2025-03`, 11 ISO-3 BRICS+ columns):
   - **Data Quality Issues**:
     - `2009-01` to `2009-12` are all `0.0` placeholder padding across all 11 countries.
     - `0.0` encodes missing observations mid-series (`RUS` stops reporting non-zero after `2022-03`, `48` zeros; `ETH` has `47` zeros before `2012-12`; `EGY` `30` zeros).
     - Ends at `2025-03` (missing `2025-04` to `2026-08`).
4. **`Global_Policy_Uncertainty_Data.xlsx`** (201 rows, `2010-01` to `2026-08`): `GEPU_current`, `GEPU_ppp`.
   - **Data Quality Issues**: Row `199` (`2026-08`) has `0.0` placeholder values; Row `200` is a **citation text footer row** with `NaN` numeric fields.
5. **`dxy.xlsx`** (`Sheet2`, 200 rows, `2010-01-01` to `2026-08-01`): `DXY_VALUE`, 0 nulls.
6. **`e_vix.csv`** (200 rows, `01-01-2010` to `01-08-2026` in `dd-mm-yyyy` format): `EMVOVERALLEMV` (FRED Equity Market Volatility Tracker) + 5 trailing `Unnamed` empty columns. Note: Standard CBOE `VIXCLS` is missing from the zip and can be fetched from FRED.

---

## 4. Missing Datasets & Integration Requirements

| Missing / Incomplete Variable | Scope | Impact | Action Plan |
|---|---|---|---|
| **Sovereign Risk** | 11 BRICS+ & US/UK | Not in zip files | Collect real 10Y bond yields / sovereign spreads (`GS10`, OECD `IRLTLT01*`, ICE BofA EM OAS `BAMLEMCBPIOAS`) via FRED; document countries lacking reliable sovereign series without fabricating values. |
| **US & UK Macro + GPR + EPU** | US & UK (Layer A) | Currently only Gold/Oil prices exist for US & UK | Collect genuine FRED series (`CPIAUCSL`, `GBRCPIALLMINMEI`, `FEDFUNDS`, `IRSTCI01GBM156N`, `EXUSUK`, `USEPUINDXM`, `UKEPUINDXM`, `VIXCLS`) and Caldara-Iacoviello `GPRC_USA` / `GPRC_GBR` / `GPR`. |
| **US & UK Sentiment Streams** | US & UK (2000–2026) | Articles lack country tags & 2020–2025 news gap | Tag existing corpus by publication vs discussed country + commodity relevance; supplement 2020–2025 genuine financial/geopolitical news where genuinely obtainable; distinguish no-news months/days from neutral sentiment. |
| **Daily vs Monthly Alignment** | Modeling | Zip macro/GPR/commodity series are **Monthly (`2010-01`..`2026-08`, 200 steps)** | Build unified **Monthly Panel & Commodity Forecasting** pipeline matching the authoritative BRICS+/US/UK data (using rolling window e.g. 6/12/24 months, alongside configurable `seq_length`), AND collect genuine **Daily** Oil (`DCOILWTICO`/`DCOILBRENTEU`), Gold, VIX (`VIXCLS`), and DXY (`DTWEXBGS`) series for high-frequency US/UK daily LSTM (`seq_length=30`) experiments where daily news density supports it! |

---

## 5. Recommended Implementation Sequence

1. **Extract & Validate Raw Archives (Phase 2)**: Unpack `primarayVardatan1.zip` and `macro_economicdata.zip` to `data/raw/`, clean anomalies (trailing citation row, placeholder zeros in EPU/Inflation, `dd-mm-yyyy` dates, `Iran_IRR` gap report), and collect FRED/Iacoviello US, UK, Global VIX, and Sovereign Risk series with full provenance metadata (`data/metadata/variable_registry.csv`).
2. **Data Coverage Reports (Phase 2)**: Emit machine-generated coverage & missingness reports per variable and across all 11 BRICS+ + US/UK countries.
3. **News Provenance, Geography Tagging & 2020–2025 Gap Assessment (Phase 3)**: Add explicit geographical & role metadata (`pub_country`, `discussed_country`, `event_region`, `commodity_focus`) separating US, UK, and BRICS+/Global news, fix `local_files_only` bug in DAPT/Classifier scripts, and implement human-annotation pilot tooling + verified inference script generating `Sentiment Score = P(Pos) - P(Neg)`.
4. **Sentiment Feature Engineering (Phase 4)**: Implement all 20 daily/monthly sentiment metrics preserving missing-vs-neutral distinction (`no_news_flag`), lag alignment, and zero lookahead bias.
5. **Unified Dataset Builder (Phases 5–6)**: Build unified clean datasets for US, UK, US+UK, 11-country BRICS+ panel, and Global commodities, with realized volatility & chronological train/val/test scalers.
6. **GPR-LSTM, Ablations, Benchmarks & Crisis/Statistical Evaluation (Phases 7–10)**: Implement PyTorch multivariate LSTM (Oil & Gold; Returns & Realized Volatility), 5-model ablation (`A: LSTM-Base` through `E: Extended GPR-LSTM`) + sentiment geo-ablations (`US only`, `UK only`, `US+UK`, `BRICS+/Intl`), benchmarks (`ARIMA`, `ARIMAX`, `GARCH`, `GJR-GARCH`, `XGBoost`), documented crisis-period stratification, and statistical tests (`Diebold-Mariano`, `Clark-West`, `MCS`), plus updated Colab notebooks and unit tests.
