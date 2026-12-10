# Automated Test & Execution Report (`TEST_REPORT.md`)

**Report Date**: 2026-12-10  
**Environment**: Local CPU (`Python 3.13.12`, `PyTorch 2.12.0+cpu`)

---

## 1. Automated Pytest Suite (`15 / 15 PASSED`)
Executed via `python -m pytest tests/ -v`:

| Test Module | Test Name | Status | Scope Verified |
| :--- | :--- | :---: | :--- |
| `tests/test_adf.py` | `test_adf_result_completeness` | **PASSED** | ADF/PP/KPSS columns, lag, critical values, decision |
| `tests/test_data_validation.py` | `test_brics_country_canonicalization` | **PASSED** | 11 BRICS+ canonical mapping |
| `tests/test_data_validation.py` | `test_duplicate_and_benchmark_checks` | **PASSED** | Country-month duplicates & repeated benchmark detection |
| `tests/test_evaluation.py` | `test_metrics_and_coefficient_table_generation` | **PASSED** | MAE, RMSE, MAPE, QLIKE, VaR, DM, CW, HAC OLS tables |
| `tests/test_leakage.py` | `test_chronological_no_temporal_or_scaling_leakage` | **PASSED** | Strict train <= val <= test dates & train-only scaler fit |
| `tests/test_lstm.py` | `test_lstm_and_transformer_shapes_and_checkpoint_roundtrip` | **PASSED** | LSTM + Transformer dims & checkpoint save/reload |
| `tests/test_pipeline.py` | `test_geography_separates_pub_from_discussed` | **PASSED** | Publication origin vs discussed country independence |
| `tests/test_pipeline.py` | `test_sentiment_score_and_no_news_distinct_from_neutral` | **PASSED** | `S_k = P(Pos)-P(Neg)`, `no_news_flag=1` -> `NaN`, lag=1 |
| `tests/test_pipeline.py` | `test_chronological_sequences_and_lstm_forward` | **PASSED** | Sequence window shapes & positive Softplus vol output |
| `tests/test_pipeline.py` | `test_statistical_tests` | **PASSED** | DM, Clark-West, MCS statistical math |
| `tests/test_sentiment.py` | `test_finbert_label_mapping_and_score_bounds` | **PASSED** | `{0: pos, 1: neg, 2: neu}`, `sum(probs)=1`, `[-1,+1]` bounds |
| `tests/test_sentiment.py` | `test_us_uk_origin_vs_discussed` | **PASSED** | US publisher discussing UK retained as UK-relevant |
| `tests/test_temporal_alignment.py` | `test_date_alignment_and_vix_monthly_average` | **PASSED** | Daily VIXCLS -> monthly mean convention |
| `tests/test_temporal_alignment.py` | `test_pct_return_and_yoy_inflation` | **PASSED** | `100*dln(P)` and `100*(CPI_t/CPI_{t-12}-1)` |
| `tests/test_temporal_alignment.py` | `test_forecast_origin_lag` | **PASSED** | Forecast-origin predictor shift(`lag=1`) |

## 2. Pipeline Execution Status
| Component | Status | Notes |
| :--- | :--- | :--- |
| Data Ingestion, Archive Cleaning & FRED/Yahoo/GPR Collection | **PASSED** | Real data validated (`global_commodity_monthly`, `country_panel_monthly`) |
| Stationarity Suite (`scripts/run_adf_tests.py`) | **PASSED** | 97 global & BRICS+ series tested (ADF, PP, KPSS) |
| Econometric Suite (`scripts/run_country_regressions.py`) | **PASSED** | Country OLS, Global MMR, Panel FE/RE + Hausman, Cointegration, VARX, Diagnostics |
| Ablation & Benchmark Suite (`scripts/run_ablation.py`) | **PASSED (Monthly CPU)** | 60 model-task evaluations (`seq_len=12`); `seq_len=30` sensitivity ready for Colab |
| Final Synthesis & Crisis/Safe-Haven (`scripts/generate_report.py`) | **PASSED** | Exports CSV, XLSX, MD & JSON tables |
| 18 Google Colab Notebooks (`00`–`17`) | **VALIDATED (JSON + AST)** | All 18 passed `nbformat.validate()` and Python `ast.parse()` locally |
| Stage 1 DAPT & Stage 2 GeoFinBERT Training (`05`–`06`) | **REQUIRES GOOGLE COLAB GPU** | Only 1-epoch CPU smoke test run locally; full 3/4-epoch GPU training pending on Colab |
| Full 14,486-Article Inference (`07`) & US/UK Sentiment (`08`–`10`) | **PARTIALLY EXECUTED / REQUIRES GPU** | Verified on 400-article slice locally; 2020–2025 news gap noted cleanly (`NaN`/`no_news_flag`) |
| Sovereign Risk (`SR_{i,t}`) Across All 11 BRICS+ | **PARTIALLY BLOCKED BY DATA AVAILABILITY** | Available via FRED 10Y spreads for ZAF, IND, RUS (and UK/US); remaining countries preserved as missing |
