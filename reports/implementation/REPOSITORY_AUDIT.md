# Repository Audit Report (`REPOSITORY_AUDIT.md`)

**Audit Date**: 2026-12-10  
**Repository**: `https://github.com/angelina-2206/GeoFinBERT`  
**Primary Specification**: `Draft.pdf` (*Geopolitical Risk, Gold and Crude Oil Prices*, Sections 1–5)  
**Audit Scope**: Complete inspection of source modules, configurations, raw/processed datasets, model checkpoints, scripts, tests, and notebooks prior to restructuring.

---

## 1. What Is Already Implemented
- **GeoFinBERT Core NLP Pipeline (`src/geofinbert/`)**:
  - `data/fetcher.py`, `data/preprocessor.py`, `data/dataset.py`: News ingestion from Hugging Face datasets (`venkatreddyc`, `newsdata01`, `SaguaroCapital`, `cyrilzhang/financial_phrasebank_split`), text cleaning, SHA-256 + 15-word prefix deduplication, schema checks, and chronological splits (`70/15/15`).
  - `models/dapt.py`, `models/classifier.py`: Stage 1 `BertForMaskedLM` encoder transfer and Stage 2 3-class sequence classification (`0=positive, 1=negative, 2=neutral`) with balanced class weights.
  - `training/trainer_dapt.py`, `training/trainer_classifier.py`, `inference.py`, `evaluation/metrics.py`: Training loops, early stopping, Macro-F1 evaluation, and batched inference.
- **Data Archives & Initial Phase 2–10 Modules (Added 2026-12-03)**:
  - `primarayVardatan1.zip` & `macro_economicdata.zip` extracted and cleaned via `src/geofinbert/data/archive_loader.py`.
  - External collector (`src/geofinbert/data/external_collector.py`) fetching FRED (`VIXCLS`, `DTWEXBGS`, `USEPUINDXM`, `UKEPUINDXM`, `CPIAUCSL`, `FEDFUNDS`, `GS10`, `BAA10YM`, OECD UK/BRICS yields), Caldara–Iacoviello (`data_gpr_export.xls`), and Yahoo Finance (`GC=F`, `CL=F`, `BZ=F`).
  - Initial sentiment geography (`sentiment/geography.py`), feature engineering (`sentiment/feature_engineering.py`), unified dataset builder (`data/unified_builder.py`), PyTorch LSTM (`forecasting/lstm_model.py`), benchmarks (`forecasting/benchmarks.py`), and DM/CW/MCS tests (`evaluation/forecast_metrics.py`).

## 2. What Is Partially Implemented
- **Notebooks (`notebooks/`)**: Currently 7 consolidated notebooks exist (`01_data_audit.ipynb`–`07_model_evaluation.ipynb`) alongside legacy `01`–`04`; missing the full 18-notebook modular sequence (`00` through `17`) required for independent step-by-step Colab execution, Google Drive persistence, and `Draft.pdf` analytical coverage.
- **Sentiment Streams**: `run_inference.py` was only verified locally on 400 CPU slice rows (`2000–2005`) using `GeoFinBERT-smoke`. Full 14,486-article inference, US vs. UK topic/country-targeted breakdowns (`US_SENT`, `UK_SENT`, BRICS+ country mentions), and sentiment determinants/mediation models have not yet been executed or modularized.
- **Forecasting Benchmarks**: `ARIMA`, `ARIMAX`, `GARCH(1,1)`, `GJR-GARCH(1,1)`, and `XGBoost` exist, whereas `No-change`, `EGARCH`, `ARIMA-GARCH`, `HAR-RV` / `HAR-RV-X`, `VAR` / `VECM`, `Transformer`, `VaR` violation rates, `MAPE` on price levels, `Permutation Importance`, and `SHAP` are missing or incomplete.

## 3. What Is Missing Completely
1. **Dedicated Econometric Pipeline (`src/geofinbert/econometrics/`)**:
   - Descriptive statistics & correlation suites aligned to `Draft.pdf`.
   - Formal stationarity suite (`ADF`, `Phillips–Perron`, `KPSS`) reporting full structured tables across all variables and 11 BRICS+ countries.
   - Country-wise regressions (Gold & Oil separately), Multivariate Multiple Regression (MMR), `VARX`/`SVARX`/`VECM`, Johansen/Engle–Granger cointegration, panel estimators (FE/RE/Hausman), and econometric robustness checks.
2. **Dedicated Volatility & Analysis Packages (`src/geofinbert/volatility/`, `src/geofinbert/analysis/`)**:
   - `garch.py`, `gjr_garch.py` (with `EGARCH` & `ARIMA-GARCH`), `har.py` (`HAR-RV`, `HAR-RV-X`), and `evaluation.py` (QLIKE + VaR Kupiec violation tests).
   - `crisis.py`, `event_study.py`, `mediation.py` (`GPR -> SENT -> {R_Oil, R_Gold}`), `safe_haven.py` (Baur–Lucey conditional hedge/safe-haven), and `country_comparison.py`.
3. **Structured Packaging & Metadata**:
   - `pyproject.toml`, `.env.example`, `configs/{geofinbert,econometric,lstm,colab}_config.yaml`, `data/{external,sentiment}/`, `src/geofinbert/utils/{logging,reproducibility,paths,reporting}.py`, `tests/` split into the 7 dedicated test modules, `reports/{implementation,descriptive,econometric,sentiment,forecasting,ablation,crisis,final_paper}/`.

## 4. Datasets Present & Actual Coverage (`2010-01` to `2026-08`)
- **Primary Commodity Archive (`primarayVardatan1.zip`)**:
  - `gold&oilO.xlsx` & `gold_and_oil_log_returns.xlsx`: 11 BRICS+ (`Brazil, Russia, India, China, South Africa, Egypt, Ethiopia, Iran, Saudi Arabia, UAE, Indonesia`) + `US&UK` (`United States`, `United Kingdom`), monthly `2010-01` to `2026-08` (UAE extends to `2026-11`; US/UK/China/India/Saudi oil had 3 missing months `2026-06..08`).
  - **Important Empirical Finding**: Country-labeled prices contain **repeated international benchmarks** (31 identical Gold pairs, e.g., China=India=Saudi=US=UK and Brazil=Egypt=Ethiopia=Indonesia=Iran=South Africa=UAE; 13 identical Oil pairs). Per `Draft.pdf` Section 5.2.2 & 5.6.1, repeated benchmarks must be treated as common global indicators (`G_t`) rather than 11 independent markets.
- **Geopolitical Risk (`gpr_index.xlsx` + Caldara–Iacoviello `data_gpr_export.xls`)**:
  - 11 BRICS+ monthly country GPR indices (`2010-01` to `2026-10`), `THREATS_GPR_AI` (`GPRT`) and `ACTS_GPR_AI` (`GPRA`) (`2010-01` to `2026-08`), plus `GPRC_USA`, `GPRC_GBR`, and global `GPR` (`1900-01` to `2026-11`).
- **Macroeconomic & Global Financial Data (`macro_economicdata.zip` + `data/raw/external/`)**:
  - `BRICS_USD_Master_Flat.csv`: Monthly FX per USD (`2010-01`–`2026-08`); `Iran_IRR` has 167/200 months (33 missing months `2014–2016`).
  - `BRICS_Interest_Rates_Grids_Jan2010_Aug2026.xlsx`: 200 months across all 11 BRICS+ (0 nulls).
  - `infaltionrealnf.xlsx`: Ends `2025-03`; contains `0.0` placeholder blocks (`RUS` stops `2022-03`, `ETH` starts `2012-12`, `2009` padded zeros -> converted to `NaN`). Notice also `HCPI_M` raw CPI formula compatibility vs YoY archive values is documented.
  - `dxy.xlsx` vs `FRED:DTWEXBGS`: Verified correlation `0.999999999997` (exact match to Federal Reserve Nominal Broad USD Index).
  - `e_vix.csv` (`EMVOVERALLEMV`, corr `0.686` with VIX) vs `FRED:VIXCLS`: True CBOE `VIXCLS` monthly average collected from FRED (`2009-01`–`2026-11`).
  - `Global_Policy_Uncertainty_Data.xlsx` (`GEPU`) + `FRED:USEPUINDXM` (`US EPU`, primary per `Draft.pdf` Section 5.2.4.C) + `FRED:UKEPUINDXM`.
  - **Sovereign Risk (`SR_{i,t}`)**: Available on FRED via 10Y bond spreads over US `GS10` for UK (`100%`), South Africa (`100%`), India (`88.5%`), Russia (`51.0%`), US HY/Baa spreads (`100%`), and recent EM OAS (`2023-12`–`2026-11`), while Brazil, China, Egypt, Ethiopia, Iran, Saudi Arabia, UAE, Indonesia lack long-horizon FRED sovereign spread series (preserved as missing without fabrication).
- **News Text Corpora (`data/processed/`)**:
  - `unlabeled_dapt_corpus.parquet` (`14,486` articles): spans `2000-02-15` to `2026-08-26`, **with 0 articles in `2020–2025`**!
  - `human_labeled_sentiment_corpus.parquet` (`6,809` articles): spans `2000-02-15` to `2019-01-31` (`99.4%` gold market articles; `41` Financial PhraseBank rows; unbalanced `51.1%` pos / `44.2%` neg / `4.7%` neu).

## 5. Existing FinBERT Model Status & Label Mapping
- **Production Weights**: **Not yet trained on Colab GPU**. Only smoke-test CPU checkpoints (`GeoFinBERT-DAPT-smoke`, `GeoFinBERT-smoke`) exist locally, and `models/prosus_finbert/model.safetensors` is an incomplete 9 MB artifact.
- **Label Mapping Verified**: `0: positive`, `1: negative`, `2: neutral`, consistent with `S_k = P(pos) - P(neg) = probs[:, 0] - probs[:, 1]`.

## 6. Bugs & Inconsistencies Identified
1. **Return Scaling Discrepancy**: `gold_and_oil_log_returns.xlsx` stores decimal returns (`0.0273`), whereas `Draft.pdf` Equations in Section 5.4.1 & 5.2.4.B specify **percentage** returns `100 * (ln P_t - ln P_{t-1})` and `100 * ln(DXY_t / DXY_{t-1})`. Must standardize to `100 *` percentage returns cleanly.
2. **Monthly Sequence Length vs. Sample Size**: `Draft.pdf` / Prompt specifies initial LSTM `seq_len = 30` months, which on a 200-month sample leaves ~170 usable sequences (`~77` train `<=2018`, `48` val `2019-2022`, `44` test `2023-2026`). We must support configurable `seq_len` (default `30` per spec, plus conservative sensitivity checks at `seq_len = 6, 12, 24` with low-capacity regularisation to prevent overfitting).
3. **`e_vix.csv` Mislabeling**: Stored `EMVOVERALLEMV` rather than CBOE `VIXCLS`; resolved by explicitly using `FRED:VIXCLS`.
4. **`utils.py` Single-File vs Package**: Convert `src/geofinbert/utils.py` cleanly into `src/geofinbert/utils/` package with backwards-compatible re-exports.
5. **18-Notebook Gap**: Current 7 notebooks must be replaced/expanded into the full 18 modular Colab notebooks (`00`–`17`) with Google Drive persistence and syntax/import validation.

## 7. Required Integration Plan
1. Restructure package layout, configs (`6` YAMLs), `pyproject.toml`, `.env.example`, and `utils/` subpackage cleanly.
2. Standardize `data/` pipeline (`collection.py`, `validation.py`, `preprocessing.py`, `alignment.py`, `dataset_builder.py`) producing explicit Country-level `D_{i,t}` (`100*` pct returns) and Global Commodity `G_t` datasets.
3. Build `econometrics/` (`descriptive.py`, `stationarity.py`, `regression.py`, `panel.py`, `diagnostics.py`, `cointegration.py`, `robustness.py`), `volatility/` (`garch.py`, `gjr_garch.py`, `har.py`, `evaluation.py`), and `analysis/` (`crisis.py`, `event_study.py`, `mediation.py`, `safe_haven.py`, `country_comparison.py`).
4. Align `sentiment/` (`finbert_loader.py`, `inference.py`, `aggregation.py`, `topic_classification.py`, `country_attribution.py`, `evaluation.py`) supporting `US_SENT`, `UK_SENT`, and US/UK country-targeted BRICS+ streams.
5. Complete `forecasting/` (`lstm.py`, `dataset.py`, `training.py`, `prediction.py`, `evaluation.py`, `ablation.py`, `feature_importance.py` + `No-change`, `ARIMA`, `ARIMAX`, `VAR/VECM`, `XGBoost`, `Transformer`, `SHAP`).
6. Generate & validate all 18 Colab `.ipynb` notebooks (`00`–`17`), 12 CLI scripts, 7 pytest modules (`reports/implementation/TEST_REPORT.md`), notebook audit (`reports/implementation/COLAB_NOTEBOOK_STATUS.md`), automated report generator, and deliverable ZIP archive.
