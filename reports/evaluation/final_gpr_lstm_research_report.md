# GeoFinBERT + GPR-LSTM: Integrated Research Evaluation Report

*(All metrics below are generated strictly from executed chronological out-of-sample experiments.)*

## 1. Methodology Overview
- **Primary Focus (Layer A)**: United States & United Kingdom commodity, geopolitical risk (`GPRC_USA`, `GPRC_GBR`), policy uncertainty (`USEPUINDXM`, `UKEPUINDXM`), macro indicators, and separate US/UK GeoFinBERT sentiment streams.
- **International Scope (Layer B)**: All 11 BRICS+ economies (`Brazil, Russia, India, China, South Africa, Egypt, Ethiopia, Iran, Saudi Arabia, UAE, Indonesia`) with country-specific GPR, inflation, FX, interest rates, and available sovereign yield spreads.
- **Global Indicators (Layer C)**: `VIXCLS`, `EMVOVERALLEMV`, `DXY`, `DTWEXBGS`, `GEPU`, `GPRT`, `GPRA` explicitly tracked as global variables without false cross-country replication.
- **Chronological Validation**: Strict causal train (`<=2018`), validation (`2019–2022`), and out-of-sample test (`2023–2026`) partitioning with train-only scalers and lag-1 predictors.

## 2. Monthly Ablation & Benchmark Results (Test: 2023–2026)
![Monthly Ablation RMSE](../figures/monthly_ablation_rmse.png)

|      mae |     rmse |   directional_accuracy_pct |   n | frequency   | commodity   | task       | model                     |   n_features |      qlike |
|---------:|---------:|---------------------------:|----:|:------------|:------------|:-----------|:--------------------------|-------------:|-----------:|
| 0.055377 | 0.079056 |                      60    |  40 | monthly     | oil         | return     | A_LSTM_Base               |           12 | nan        |
| 0.07121  | 0.100342 |                      57.5  |  40 | monthly     | oil         | return     | B_LSTM_GPR                |           17 | nan        |
| 0.058444 | 0.08288  |                      62.5  |  40 | monthly     | oil         | return     | C_LSTM_Sentiment_US_UK    |           20 | nan        |
| 0.055892 | 0.079638 |                      60    |  40 | monthly     | oil         | return     | C1_LSTM_Sentiment_US_only |           16 | nan        |
| 0.055892 | 0.079638 |                      60    |  40 | monthly     | oil         | return     | C2_LSTM_Sentiment_UK_only |           16 | nan        |
| 0.054126 | 0.077112 |                      60    |  40 | monthly     | oil         | return     | C3_LSTM_Sentiment_All_Geo |           32 | nan        |
| 0.072888 | 0.099133 |                      57.5  |  40 | monthly     | oil         | return     | D_GPR_LSTM_US_UK          |           25 | nan        |
| 0.061116 | 0.079553 |                      55    |  40 | monthly     | oil         | return     | D_GPR_LSTM_US_only        |           21 | nan        |
| 0.061116 | 0.079553 |                      55    |  40 | monthly     | oil         | return     | D_GPR_LSTM_UK_only        |           21 | nan        |
| 0.176043 | 0.194541 |                      55    |  40 | monthly     | oil         | return     | E_Extended_GPR_LSTM       |           53 | nan        |
| 0.055268 | 0.075334 |                      67.5  |  40 | monthly     | oil         | return     | Benchmark_ARIMA           |            1 | nan        |
| 0.060761 | 0.080933 |                      57.5  |  40 | monthly     | oil         | return     | Benchmark_ARIMAX          |            6 | nan        |
| 0.11784  | 0.143201 |                      55    |  40 | monthly     | oil         | return     | Benchmark_XGBoost         |           53 | nan        |
| 0.048974 | 0.054161 |                     nan    |  41 | monthly     | oil         | volatility | A_LSTM_Base               |           12 |   0.996797 |
| 0.06298  | 0.070851 |                     nan    |  41 | monthly     | oil         | volatility | B_LSTM_GPR                |           17 |   1.20151  |
| 0.034274 | 0.04103  |                     nan    |  41 | monthly     | oil         | volatility | C_LSTM_Sentiment_US_UK    |           20 |   0.78534  |
| 0.027705 | 0.038478 |                     nan    |  41 | monthly     | oil         | volatility | C1_LSTM_Sentiment_US_only |           16 |   1.21686  |
| 0.027705 | 0.038478 |                     nan    |  41 | monthly     | oil         | volatility | C2_LSTM_Sentiment_UK_only |           16 |   1.21686  |
| 0.082647 | 0.087659 |                     nan    |  41 | monthly     | oil         | volatility | C3_LSTM_Sentiment_All_Geo |           32 |   1.44886  |
| 0.069064 | 0.080601 |                     nan    |  41 | monthly     | oil         | volatility | D_GPR_LSTM_US_UK          |           25 |   1.27083  |
| 0.041389 | 0.047632 |                     nan    |  41 | monthly     | oil         | volatility | D_GPR_LSTM_US_only        |           21 |   0.907279 |
| 0.041389 | 0.047632 |                     nan    |  41 | monthly     | oil         | volatility | D_GPR_LSTM_UK_only        |           21 |   0.907279 |
| 0.035162 | 0.042587 |                     nan    |  41 | monthly     | oil         | volatility | E_Extended_GPR_LSTM       |           53 |   0.834546 |
| 0.025077 | 0.035433 |                     nan    |  41 | monthly     | oil         | volatility | Benchmark_ARIMA           |            1 |   0.888622 |
| 0.0263   | 0.036408 |                     nan    |  41 | monthly     | oil         | volatility | Benchmark_ARIMAX          |            6 |   0.923678 |
| 0.035461 | 0.049145 |                     nan    |  41 | monthly     | oil         | volatility | Benchmark_GARCH           |            1 |   0.831552 |
| 0.036306 | 0.044868 |                     nan    |  41 | monthly     | oil         | volatility | Benchmark_GJR_GARCH       |            1 |   0.889981 |
| 0.075853 | 0.080512 |                     nan    |  41 | monthly     | oil         | volatility | Benchmark_XGBoost         |           53 |   1.34174  |
| 0.038545 | 0.048807 |                      65.12 |  43 | monthly     | gold        | return     | A_LSTM_Base               |           12 | nan        |
| 0.062528 | 0.074766 |                      37.21 |  43 | monthly     | gold        | return     | B_LSTM_GPR                |           17 | nan        |
| 0.038918 | 0.05177  |                      65.12 |  43 | monthly     | gold        | return     | C_LSTM_Sentiment_US_UK    |           20 | nan        |
| 0.03888  | 0.048752 |                      60.47 |  43 | monthly     | gold        | return     | C1_LSTM_Sentiment_US_only |           16 | nan        |
| 0.03888  | 0.048752 |                      60.47 |  43 | monthly     | gold        | return     | C2_LSTM_Sentiment_UK_only |           16 | nan        |
| 0.040008 | 0.054429 |                      65.12 |  43 | monthly     | gold        | return     | C3_LSTM_Sentiment_All_Geo |           32 | nan        |
| 0.045144 | 0.054716 |                      32.56 |  43 | monthly     | gold        | return     | D_GPR_LSTM_US_UK          |           25 | nan        |
| 0.037746 | 0.048381 |                      62.79 |  43 | monthly     | gold        | return     | D_GPR_LSTM_US_only        |           21 | nan        |
| 0.037746 | 0.048381 |                      62.79 |  43 | monthly     | gold        | return     | D_GPR_LSTM_UK_only        |           21 | nan        |
| 0.033703 | 0.044613 |                      81.4  |  43 | monthly     | gold        | return     | E_Extended_GPR_LSTM       |           53 | nan        |
| 0.041758 | 0.051845 |                      48.84 |  43 | monthly     | gold        | return     | Benchmark_ARIMA           |            1 | nan        |
| 0.043141 | 0.053309 |                      34.88 |  43 | monthly     | gold        | return     | Benchmark_ARIMAX          |            6 | nan        |
| 0.041826 | 0.051935 |                      48.84 |  43 | monthly     | gold        | return     | Benchmark_XGBoost         |           53 | nan        |
| 0.015446 | 0.025927 |                     nan    |  43 | monthly     | gold        | volatility | A_LSTM_Base               |           12 |   1.28682  |
| 0.014996 | 0.024113 |                     nan    |  43 | monthly     | gold        | volatility | B_LSTM_GPR                |           17 |   0.842583 |
| 0.015607 | 0.022581 |                     nan    |  43 | monthly     | gold        | volatility | C_LSTM_Sentiment_US_UK    |           20 |   0.549419 |
| 0.014762 | 0.024358 |                     nan    |  43 | monthly     | gold        | volatility | C1_LSTM_Sentiment_US_only |           16 |   0.904162 |
| 0.014762 | 0.024358 |                     nan    |  43 | monthly     | gold        | volatility | C2_LSTM_Sentiment_UK_only |           16 |   0.904162 |
| 0.015022 | 0.02518  |                     nan    |  43 | monthly     | gold        | volatility | C3_LSTM_Sentiment_All_Geo |           32 |   1.07352  |
| 0.026197 | 0.029438 |                     nan    |  43 | monthly     | gold        | volatility | D_GPR_LSTM_US_UK          |           25 |   0.607805 |
| 0.019303 | 0.024702 |                     nan    |  43 | monthly     | gold        | volatility | D_GPR_LSTM_US_only        |           21 |   0.775202 |
| 0.019303 | 0.024702 |                     nan    |  43 | monthly     | gold        | volatility | D_GPR_LSTM_UK_only        |           21 |   0.775202 |
| 0.016891 | 0.023451 |                     nan    |  43 | monthly     | gold        | volatility | E_Extended_GPR_LSTM       |           53 |   0.594753 |
| 0.013348 | 0.018388 |                     nan    |  43 | monthly     | gold        | volatility | Benchmark_ARIMA           |            1 |   0.332074 |
| 0.015093 | 0.021802 |                     nan    |  43 | monthly     | gold        | volatility | Benchmark_ARIMAX          |            6 |   1.09451  |
| 0.018431 | 0.023056 |                     nan    |  43 | monthly     | gold        | volatility | Benchmark_GARCH           |            1 |   0.49385  |
| 0.01817  | 0.022707 |                     nan    |  43 | monthly     | gold        | volatility | Benchmark_GJR_GARCH       |            1 |   0.483121 |
| 0.013393 | 0.019166 |                     nan    |  43 | monthly     | gold        | volatility | Benchmark_XGBoost         |           53 |   0.567421 |

## 3. Statistical Significance Tests (Diebold–Mariano & Clark–West vs. LSTM-Base)
| frequency   | commodity   | task       | challenger             | baseline    |   dm_stat |   dm_pvalue |   cw_stat |   cw_pvalue |
|:------------|:------------|:-----------|:-----------------------|:------------|----------:|------------:|----------:|------------:|
| monthly     | oil         | return     | B_LSTM_GPR             | A_LSTM_Base |    2.4348 |      0.0196 |   -1.1106 |      0.8666 |
| monthly     | oil         | return     | C_LSTM_Sentiment_US_UK | A_LSTM_Base |    2.0859 |      0.0436 |   -1.7228 |      0.9575 |
| monthly     | oil         | return     | D_GPR_LSTM_US_UK       | A_LSTM_Base |    3.2269 |      0.0025 |   -1.4367 |      0.9246 |
| monthly     | oil         | return     | E_Extended_GPR_LSTM    | A_LSTM_Base |    6.9279 |      0      |   -1.6043 |      0.9457 |
| monthly     | oil         | return     | Benchmark_ARIMAX       | A_LSTM_Base |    0.3905 |      0.6983 |  nan      |    nan      |
| monthly     | oil         | return     | Benchmark_XGBoost      | A_LSTM_Base |    4.3582 |      0.0001 |  nan      |    nan      |
| monthly     | oil         | volatility | B_LSTM_GPR             | A_LSTM_Base |    4.0254 |      0.0002 |   -3.8282 |      0.9999 |
| monthly     | oil         | volatility | C_LSTM_Sentiment_US_UK | A_LSTM_Base |   -4.5228 |      0.0001 |    7.7615 |      0      |
| monthly     | oil         | volatility | D_GPR_LSTM_US_UK       | A_LSTM_Base |    3.862  |      0.0004 |   -2.8704 |      0.9979 |
| monthly     | oil         | volatility | E_Extended_GPR_LSTM    | A_LSTM_Base |   -2.5114 |      0.0162 |    6.5253 |      0      |
| monthly     | oil         | volatility | Benchmark_ARIMAX       | A_LSTM_Base |   -0.2791 |      0.7816 |  nan      |    nan      |
| monthly     | oil         | volatility | Benchmark_XGBoost      | A_LSTM_Base |    6.6731 |      0      |  nan      |    nan      |
| monthly     | gold        | return     | B_LSTM_GPR             | A_LSTM_Base |    3.7033 |      0.0006 |   -1.1533 |      0.8756 |
| monthly     | gold        | return     | C_LSTM_Sentiment_US_UK | A_LSTM_Base |    1.0387 |      0.3049 |   -0.5235 |      0.6997 |
| monthly     | gold        | return     | D_GPR_LSTM_US_UK       | A_LSTM_Base |    2.0487 |      0.0468 |   -1.0012 |      0.8416 |
| monthly     | gold        | return     | E_Extended_GPR_LSTM    | A_LSTM_Base |   -2.2584 |      0.0292 |    2.6488 |      0.004  |
| monthly     | gold        | return     | Benchmark_ARIMAX       | A_LSTM_Base |    1.9696 |      0.0555 |  nan      |    nan      |
| monthly     | gold        | return     | Benchmark_XGBoost      | A_LSTM_Base |    1.3999 |      0.1689 |  nan      |    nan      |
| monthly     | gold        | volatility | B_LSTM_GPR             | A_LSTM_Base |   -1.6206 |      0.1126 |    2.1323 |      0.0165 |
| monthly     | gold        | volatility | C_LSTM_Sentiment_US_UK | A_LSTM_Base |   -2.0775 |      0.0439 |    3.1826 |      0.0007 |
| monthly     | gold        | volatility | D_GPR_LSTM_US_UK       | A_LSTM_Base |   -1.3111 |      0.1969 |    2.6287 |      0.0043 |
| monthly     | gold        | volatility | E_Extended_GPR_LSTM    | A_LSTM_Base |   -1.9542 |      0.0574 |    3.385  |      0.0004 |
| monthly     | gold        | volatility | Benchmark_ARIMAX       | A_LSTM_Base |   -0.2829 |      0.7787 |  nan      |    nan      |
| monthly     | gold        | volatility | Benchmark_XGBoost      | A_LSTM_Base |   -1.4308 |      0.1599 |  nan      |    nan      |

## 4. Geopolitical Crisis vs. Normal Period Stratification
|      mae |     rmse |   directional_accuracy_pct |   n | frequency   | commodity   | task       | regime         | model                     |      qlike |
|---------:|---------:|---------------------------:|----:|:------------|:------------|:-----------|:---------------|:--------------------------|-----------:|
| 0.058265 | 0.089623 |                      56.52 |  23 | monthly     | oil         | return     | Crisis_Periods | A_LSTM_Base               | nan        |
| 0.087132 | 0.121008 |                      43.48 |  23 | monthly     | oil         | return     | Crisis_Periods | B_LSTM_GPR                | nan        |
| 0.063906 | 0.094975 |                      60.87 |  23 | monthly     | oil         | return     | Crisis_Periods | C_LSTM_Sentiment_US_UK    | nan        |
| 0.059818 | 0.091382 |                      56.52 |  23 | monthly     | oil         | return     | Crisis_Periods | C1_LSTM_Sentiment_US_only | nan        |
| 0.059818 | 0.091382 |                      56.52 |  23 | monthly     | oil         | return     | Crisis_Periods | C2_LSTM_Sentiment_UK_only | nan        |
| 0.057186 | 0.087961 |                      56.52 |  23 | monthly     | oil         | return     | Crisis_Periods | C3_LSTM_Sentiment_All_Geo | nan        |
| 0.083316 | 0.113848 |                      43.48 |  23 | monthly     | oil         | return     | Crisis_Periods | D_GPR_LSTM_US_UK          | nan        |
| 0.065128 | 0.088531 |                      47.83 |  23 | monthly     | oil         | return     | Crisis_Periods | D_GPR_LSTM_US_only        | nan        |
| 0.065128 | 0.088531 |                      47.83 |  23 | monthly     | oil         | return     | Crisis_Periods | D_GPR_LSTM_UK_only        | nan        |
| 0.180853 | 0.202315 |                      47.83 |  23 | monthly     | oil         | return     | Crisis_Periods | E_Extended_GPR_LSTM       | nan        |
| 0.054986 | 0.083708 |                      78.26 |  23 | monthly     | oil         | return     | Crisis_Periods | Benchmark_ARIMA           | nan        |
| 0.064477 | 0.091753 |                      65.22 |  23 | monthly     | oil         | return     | Crisis_Periods | Benchmark_ARIMAX          | nan        |
| 0.127271 | 0.157989 |                      47.83 |  23 | monthly     | oil         | return     | Crisis_Periods | Benchmark_XGBoost         | nan        |
| 0.051469 | 0.061953 |                      64.71 |  17 | monthly     | oil         | return     | Normal_Periods | A_LSTM_Base               | nan        |
| 0.049669 | 0.062288 |                      76.47 |  17 | monthly     | oil         | return     | Normal_Periods | B_LSTM_GPR                | nan        |
| 0.051054 | 0.062919 |                      64.71 |  17 | monthly     | oil         | return     | Normal_Periods | C_LSTM_Sentiment_US_UK    | nan        |
| 0.05058  | 0.060208 |                      64.71 |  17 | monthly     | oil         | return     | Normal_Periods | C1_LSTM_Sentiment_US_only | nan        |
| 0.05058  | 0.060208 |                      64.71 |  17 | monthly     | oil         | return     | Normal_Periods | C2_LSTM_Sentiment_UK_only | nan        |
| 0.049987 | 0.059357 |                      64.71 |  17 | monthly     | oil         | return     | Normal_Periods | C3_LSTM_Sentiment_All_Geo | nan        |
| 0.058779 | 0.074749 |                      76.47 |  17 | monthly     | oil         | return     | Normal_Periods | D_GPR_LSTM_US_UK          | nan        |
| 0.055687 | 0.065474 |                      64.71 |  17 | monthly     | oil         | return     | Normal_Periods | D_GPR_LSTM_US_only        | nan        |
| 0.055687 | 0.065474 |                      64.71 |  17 | monthly     | oil         | return     | Normal_Periods | D_GPR_LSTM_UK_only        | nan        |
| 0.169535 | 0.1835   |                      64.71 |  17 | monthly     | oil         | return     | Normal_Periods | E_Extended_GPR_LSTM       | nan        |
| 0.05565  | 0.062236 |                      52.94 |  17 | monthly     | oil         | return     | Normal_Periods | Benchmark_ARIMA           | nan        |
| 0.055734 | 0.06342  |                      47.06 |  17 | monthly     | oil         | return     | Normal_Periods | Benchmark_ARIMAX          | nan        |
| 0.105081 | 0.120335 |                      64.71 |  17 | monthly     | oil         | return     | Normal_Periods | Benchmark_XGBoost         | nan        |
| 0.053693 | 0.058229 |                     nan    |  24 | monthly     | oil         | volatility | Crisis_Periods | A_LSTM_Base               |   1.1522   |
| 0.075328 | 0.0817   |                     nan    |  24 | monthly     | oil         | volatility | Crisis_Periods | B_LSTM_GPR                |   1.46461  |
| 0.041006 | 0.047049 |                     nan    |  24 | monthly     | oil         | volatility | Crisis_Periods | C_LSTM_Sentiment_US_UK    |   0.973717 |
| 0.033682 | 0.046295 |                     nan    |  24 | monthly     | oil         | volatility | Crisis_Periods | C1_LSTM_Sentiment_US_only |   1.69338  |
| 0.033682 | 0.046295 |                     nan    |  24 | monthly     | oil         | volatility | Crisis_Periods | C2_LSTM_Sentiment_UK_only |   1.69338  |
| 0.084624 | 0.090938 |                     nan    |  24 | monthly     | oil         | volatility | Crisis_Periods | C3_LSTM_Sentiment_All_Geo |   1.58506  |
| 0.087782 | 0.096598 |                     nan    |  24 | monthly     | oil         | volatility | Crisis_Periods | D_GPR_LSTM_US_UK          |   1.60899  |
| 0.053435 | 0.05776  |                     nan    |  24 | monthly     | oil         | volatility | Crisis_Periods | D_GPR_LSTM_US_only        |   1.16846  |
| 0.053435 | 0.05776  |                     nan    |  24 | monthly     | oil         | volatility | Crisis_Periods | D_GPR_LSTM_UK_only        |   1.16846  |
| 0.04226  | 0.048853 |                     nan    |  24 | monthly     | oil         | volatility | Crisis_Periods | E_Extended_GPR_LSTM       |   1.04802  |
| 0.029928 | 0.041651 |                     nan    |  24 | monthly     | oil         | volatility | Crisis_Periods | Benchmark_ARIMA           |   1.05086  |
| 0.03029  | 0.042613 |                     nan    |  24 | monthly     | oil         | volatility | Crisis_Periods | Benchmark_ARIMAX          |   1.15186  |
| 0.044369 | 0.05886  |                     nan    |  24 | monthly     | oil         | volatility | Crisis_Periods | Benchmark_GARCH           |   1.06949  |
| 0.043153 | 0.051115 |                     nan    |  24 | monthly     | oil         | volatility | Crisis_Periods | Benchmark_GJR_GARCH       |   1.13544  |
| 0.078959 | 0.083951 |                     nan    |  24 | monthly     | oil         | volatility | Crisis_Periods | Benchmark_XGBoost         |   1.48259  |
| 0.042312 | 0.047834 |                     nan    |  17 | monthly     | oil         | volatility | Normal_Periods | A_LSTM_Base               |   0.777406 |
| 0.045547 | 0.051799 |                     nan    |  17 | monthly     | oil         | volatility | Normal_Periods | B_LSTM_GPR                |   0.83009  |
| 0.024769 | 0.03058  |                     nan    |  17 | monthly     | oil         | volatility | Normal_Periods | C_LSTM_Sentiment_US_UK    |   0.519396 |
| 0.019266 | 0.023346 |                     nan    |  17 | monthly     | oil         | volatility | Normal_Periods | C1_LSTM_Sentiment_US_only |   0.544129 |
| 0.019266 | 0.023346 |                     nan    |  17 | monthly     | oil         | volatility | Normal_Periods | C2_LSTM_Sentiment_UK_only |   0.544129 |
| 0.079856 | 0.082809 |                     nan    |  17 | monthly     | oil         | volatility | Normal_Periods | C3_LSTM_Sentiment_All_Geo |   1.25657  |
| 0.042639 | 0.049949 |                     nan    |  17 | monthly     | oil         | volatility | Normal_Periods | D_GPR_LSTM_US_UK          |   0.79343  |
| 0.024384 | 0.027601 |                     nan    |  17 | monthly     | oil         | volatility | Normal_Periods | D_GPR_LSTM_US_only        |   0.538555 |
| 0.024384 | 0.027601 |                     nan    |  17 | monthly     | oil         | volatility | Normal_Periods | D_GPR_LSTM_UK_only        |   0.538555 |
| 0.025141 | 0.031698 |                     nan    |  17 | monthly     | oil         | volatility | Normal_Periods | E_Extended_GPR_LSTM       |   0.533166 |
| 0.018228 | 0.02406  |                     nan    |  17 | monthly     | oil         | volatility | Normal_Periods | Benchmark_ARIMA           |   0.659586 |
| 0.020666 | 0.025165 |                     nan    |  17 | monthly     | oil         | volatility | Normal_Periods | Benchmark_ARIMAX          |   0.601535 |
| 0.022886 | 0.030561 |                     nan    |  17 | monthly     | oil         | volatility | Normal_Periods | Benchmark_GARCH           |   0.495643 |
| 0.026641 | 0.034157 |                     nan    |  17 | monthly     | oil         | volatility | Normal_Periods | Benchmark_GJR_GARCH       |   0.543454 |
| 0.071469 | 0.07539  |                     nan    |  17 | monthly     | oil         | volatility | Normal_Periods | Benchmark_XGBoost         |   1.14289  |
| 0.04258  | 0.053679 |                      69.23 |  26 | monthly     | gold        | return     | Crisis_Periods | A_LSTM_Base               | nan        |
| 0.070917 | 0.083178 |                      38.46 |  26 | monthly     | gold        | return     | Crisis_Periods | B_LSTM_GPR                | nan        |
| 0.045908 | 0.059006 |                      65.38 |  26 | monthly     | gold        | return     | Crisis_Periods | C_LSTM_Sentiment_US_UK    | nan        |
| 0.044826 | 0.054985 |                      61.54 |  26 | monthly     | gold        | return     | Crisis_Periods | C1_LSTM_Sentiment_US_only | nan        |
| 0.044826 | 0.054985 |                      61.54 |  26 | monthly     | gold        | return     | Crisis_Periods | C2_LSTM_Sentiment_UK_only | nan        |
| 0.044663 | 0.061712 |                      65.38 |  26 | monthly     | gold        | return     | Crisis_Periods | C3_LSTM_Sentiment_All_Geo | nan        |
| 0.049142 | 0.060472 |                      34.62 |  26 | monthly     | gold        | return     | Crisis_Periods | D_GPR_LSTM_US_UK          | nan        |
| 0.042634 | 0.054346 |                      65.38 |  26 | monthly     | gold        | return     | Crisis_Periods | D_GPR_LSTM_US_only        | nan        |
| 0.042634 | 0.054346 |                      65.38 |  26 | monthly     | gold        | return     | Crisis_Periods | D_GPR_LSTM_UK_only        | nan        |
| 0.037518 | 0.048824 |                      84.62 |  26 | monthly     | gold        | return     | Crisis_Periods | E_Extended_GPR_LSTM       | nan        |
| 0.047396 | 0.058264 |                      46.15 |  26 | monthly     | gold        | return     | Crisis_Periods | Benchmark_ARIMA           | nan        |
| 0.049848 | 0.060688 |                      26.92 |  26 | monthly     | gold        | return     | Crisis_Periods | Benchmark_ARIMAX          | nan        |
| 0.047505 | 0.058381 |                      38.46 |  26 | monthly     | gold        | return     | Crisis_Periods | Benchmark_XGBoost         | nan        |
| 0.032375 | 0.040232 |                      58.82 |  17 | monthly     | gold        | return     | Normal_Periods | A_LSTM_Base               | nan        |
| 0.049699 | 0.059646 |                      35.29 |  17 | monthly     | gold        | return     | Normal_Periods | B_LSTM_GPR                | nan        |
| 0.028228 | 0.038136 |                      64.71 |  17 | monthly     | gold        | return     | Normal_Periods | C_LSTM_Sentiment_US_UK    | nan        |
| 0.029787 | 0.037254 |                      58.82 |  17 | monthly     | gold        | return     | Normal_Periods | C1_LSTM_Sentiment_US_only | nan        |
| 0.029787 | 0.037254 |                      58.82 |  17 | monthly     | gold        | return     | Normal_Periods | C2_LSTM_Sentiment_UK_only | nan        |
| 0.03289  | 0.040851 |                      64.71 |  17 | monthly     | gold        | return     | Normal_Periods | C3_LSTM_Sentiment_All_Geo | nan        |
| 0.03903  | 0.044494 |                      29.41 |  17 | monthly     | gold        | return     | Normal_Periods | D_GPR_LSTM_US_UK          | nan        |
| 0.030271 | 0.037465 |                      58.82 |  17 | monthly     | gold        | return     | Normal_Periods | D_GPR_LSTM_US_only        | nan        |
| 0.030271 | 0.037465 |                      58.82 |  17 | monthly     | gold        | return     | Normal_Periods | D_GPR_LSTM_UK_only        | nan        |
| 0.027869 | 0.037262 |                      76.47 |  17 | monthly     | gold        | return     | Normal_Periods | E_Extended_GPR_LSTM       | nan        |
| 0.033134 | 0.040088 |                      52.94 |  17 | monthly     | gold        | return     | Normal_Periods | Benchmark_ARIMA           | nan        |
| 0.032882 | 0.039439 |                      47.06 |  17 | monthly     | gold        | return     | Normal_Periods | Benchmark_ARIMAX          | nan        |
| 0.033139 | 0.040122 |                      64.71 |  17 | monthly     | gold        | return     | Normal_Periods | Benchmark_XGBoost         | nan        |
| 0.016846 | 0.030057 |                     nan    |  26 | monthly     | gold        | volatility | Crisis_Periods | A_LSTM_Base               |   1.64491  |
| 0.016246 | 0.027728 |                     nan    |  26 | monthly     | gold        | volatility | Crisis_Periods | B_LSTM_GPR                |   0.970773 |
| 0.017349 | 0.026434 |                     nan    |  26 | monthly     | gold        | volatility | Crisis_Periods | C_LSTM_Sentiment_US_UK    |   0.700962 |
| 0.015812 | 0.028325 |                     nan    |  26 | monthly     | gold        | volatility | Crisis_Periods | C1_LSTM_Sentiment_US_only |   1.14421  |
| 0.015812 | 0.028325 |                     nan    |  26 | monthly     | gold        | volatility | Crisis_Periods | C2_LSTM_Sentiment_UK_only |   1.14421  |
| 0.016353 | 0.029367 |                     nan    |  26 | monthly     | gold        | volatility | Crisis_Periods | C3_LSTM_Sentiment_All_Geo |   1.39401  |
| 0.032737 | 0.034695 |                     nan    |  26 | monthly     | gold        | volatility | Crisis_Periods | D_GPR_LSTM_US_UK          |   0.737496 |
| 0.022828 | 0.028326 |                     nan    |  26 | monthly     | gold        | volatility | Crisis_Periods | D_GPR_LSTM_US_only        |   0.777448 |
| 0.022828 | 0.028326 |                     nan    |  26 | monthly     | gold        | volatility | Crisis_Periods | D_GPR_LSTM_UK_only        |   0.777448 |
| 0.019254 | 0.027666 |                     nan    |  26 | monthly     | gold        | volatility | Crisis_Periods | E_Extended_GPR_LSTM       |   0.786466 |
| 0.014088 | 0.020619 |                     nan    |  26 | monthly     | gold        | volatility | Crisis_Periods | Benchmark_ARIMA           |   0.364725 |
| 0.016488 | 0.025196 |                     nan    |  26 | monthly     | gold        | volatility | Crisis_Periods | Benchmark_ARIMAX          |   1.575    |
| 0.021316 | 0.026784 |                     nan    |  26 | monthly     | gold        | volatility | Crisis_Periods | Benchmark_GARCH           |   0.61136  |
| 0.020933 | 0.026307 |                     nan    |  26 | monthly     | gold        | volatility | Crisis_Periods | Benchmark_GJR_GARCH       |   0.595334 |
| 0.014476 | 0.021623 |                     nan    |  26 | monthly     | gold        | volatility | Crisis_Periods | Benchmark_XGBoost         |   0.580928 |
| 0.013306 | 0.017849 |                     nan    |  17 | monthly     | gold        | volatility | Normal_Periods | A_LSTM_Base               |   0.739158 |
| 0.013085 | 0.017169 |                     nan    |  17 | monthly     | gold        | volatility | Normal_Periods | B_LSTM_GPR                |   0.646529 |
| 0.012942 | 0.014866 |                     nan    |  17 | monthly     | gold        | volatility | Normal_Periods | C_LSTM_Sentiment_US_UK    |   0.317646 |
| 0.013157 | 0.016544 |                     nan    |  17 | monthly     | gold        | volatility | Normal_Periods | C1_LSTM_Sentiment_US_only |   0.537026 |
| 0.013157 | 0.016544 |                     nan    |  17 | monthly     | gold        | volatility | Normal_Periods | C2_LSTM_Sentiment_UK_only |   0.537026 |
| 0.012987 | 0.016874 |                     nan    |  17 | monthly     | gold        | volatility | Normal_Periods | C3_LSTM_Sentiment_All_Geo |   0.583344 |
| 0.016195 | 0.018734 |                     nan    |  17 | monthly     | gold        | volatility | Normal_Periods | D_GPR_LSTM_US_UK          |   0.409454 |
| 0.013912 | 0.017787 |                     nan    |  17 | monthly     | gold        | volatility | Normal_Periods | D_GPR_LSTM_US_only        |   0.771765 |
| 0.013912 | 0.017787 |                     nan    |  17 | monthly     | gold        | volatility | Normal_Periods | D_GPR_LSTM_UK_only        |   0.771765 |
| 0.013277 | 0.014848 |                     nan    |  17 | monthly     | gold        | volatility | Normal_Periods | E_Extended_GPR_LSTM       |   0.301546 |
| 0.012217 | 0.014318 |                     nan    |  17 | monthly     | gold        | volatility | Normal_Periods | Benchmark_ARIMA           |   0.282137 |
| 0.012961 | 0.015212 |                     nan    |  17 | monthly     | gold        | volatility | Normal_Periods | Benchmark_ARIMAX          |   0.359637 |
| 0.014019 | 0.015729 |                     nan    |  17 | monthly     | gold        | volatility | Normal_Periods | Benchmark_GARCH           |   0.31413  |
| 0.013945 | 0.015674 |                     nan    |  17 | monthly     | gold        | volatility | Normal_Periods | Benchmark_GJR_GARCH       |   0.3115   |
| 0.011737 | 0.014632 |                     nan    |  17 | monthly     | gold        | volatility | Normal_Periods | Benchmark_XGBoost         |   0.546765 |

## 6. BRICS+ 11-Country Cross-Country Comparison
![BRICS+ RMSE](../figures/brics_cross_country_rmse.png)

|      mae |     rmse |   directional_accuracy_pct |   n | country      | commodity   |   n_features |
|---------:|---------:|---------------------------:|----:|:-------------|:------------|-------------:|
| 0.082205 | 0.111727 |                      46.51 |  43 | Brazil       | oil         |           19 |
| 0.043193 | 0.056051 |                      69.77 |  43 | Brazil       | gold        |           19 |
| 0.123575 | 0.16517  |                      48.84 |  43 | Russia       | oil         |           21 |
| 0.033552 | 0.043569 |                      60.47 |  43 | Russia       | gold        |           21 |
| 0.187084 | 0.206165 |                      55    |  40 | India        | oil         |           21 |
| 0.04083  | 0.051386 |                      46.51 |  43 | India        | gold        |           21 |
| 0.072751 | 0.092666 |                      45    |  40 | China        | oil         |           19 |
| 0.04554  | 0.057528 |                      65.12 |  43 | China        | gold        |           19 |
| 0.086379 | 0.119542 |                      48.84 |  43 | South Africa | oil         |           20 |
| 0.060654 | 0.073452 |                      30.23 |  43 | South Africa | gold        |           20 |
| 0.074262 | 0.102913 |                      48.84 |  43 | Egypt        | oil         |           19 |
| 0.050664 | 0.066879 |                      69.77 |  43 | Egypt        | gold        |           19 |
| 0.073175 | 0.099973 |                      51.16 |  43 | Ethiopia     | oil         |           19 |
| 0.045267 | 0.063487 |                      69.77 |  43 | Ethiopia     | gold        |           19 |
| 0.099629 | 0.143355 |                      51.16 |  43 | Iran         | oil         |           20 |
| 0.090132 | 0.107112 |                      30.23 |  43 | Iran         | gold        |           20 |
| 0.059869 | 0.08067  |                      55    |  40 | Saudi Arabia | oil         |           19 |
| 0.056223 | 0.07786  |                      62.79 |  43 | Saudi Arabia | gold        |           19 |
| 0.089187 | 0.132469 |                      44.19 |  43 | UAE          | oil         |           19 |
| 0.047975 | 0.062608 |                      65.12 |  43 | UAE          | gold        |           19 |
| 0.075861 | 0.102351 |                      44.19 |  43 | Indonesia    | oil         |           19 |
| 0.045812 | 0.058663 |                      69.77 |  43 | Indonesia    | gold        |           19 |

## 7. Known Limitations & Transparency Disclosures
1. **Historical News Gap (2020–2025)**: Existing processed news archives contain articles across 2000–2019 and 2026, with zero articles in 2020–2025. Zero-news periods are strictly preserved via `no_news_flag=1` and `NaN` rather than coerced to neutral.
2. **Human Sentiment Label Ceiling**: Independently human-labeled ground truth ends at `2019-01-31`. Sentiment classification accuracy is evaluated strictly on 2017–2019, separately from 2023–2026 downstream commodity forecasting.
3. **GeoFinBERT Weights Status**: Full 3-epoch DAPT and 4-epoch fine-tuning require Google Colab GPU (`notebooks/02_geofinbert_training.ipynb`). Local CPU runs verify pipeline integrity using the smoke checkpoint until full Colab GPU weights are synced.
4. **Sovereign Risk Coverage**: OECD 10Y bond spreads over US Treasury (`GS10`) are available on FRED for UK, South Africa, India, and partially Russia/China; countries without reliable long-horizon sovereign series retain `NaN` without fabrication.