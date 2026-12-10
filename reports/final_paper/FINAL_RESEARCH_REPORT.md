# GeoFinBERT + GPR-LSTM: Empirical Research Execution Summary

*(All statistics below are programmatically exported from executed repository modules.)*

## 1. Hypotheses H1–H6 Evaluation Architecture
| Hypothesis | Test Specification | Empirical Evidence Source |
| :--- | :--- | :--- |
| **H1** (GPR improves return forecasts) | `LSTM-GPR` vs `LSTM-Base` + Diebold-Mariano / Clark-West | `reports/ablation/ablation_benchmark_metrics.csv` |
| **H2** (FinBERT sentiment improves return forecasts) | `LSTM-Sentiment` vs `LSTM-Base` (`US_SENT`, `UK_SENT`) | `reports/ablation/ablation_benchmark_metrics.csv` |
| **H3** (`GPR-LSTM` beats GARCH / HAR-RV) | `GPR-LSTM` vs `GARCH(1,1)`, `GJR-GARCH`, `EGARCH`, `HAR-RV` | `reports/ablation/ablation_benchmark_metrics.csv` |
| **H4** (GPR stronger on Oil volatility than price levels) | `MMR` Oil Vol vs Oil Returns / Price Levels | `reports/econometric/global_mmr_regressions.csv` |
| **H5** (Gold differs from Oil: safe-haven / hedging) | Baur-Lucey Safe-Haven Regression & Spillovers | `reports/crisis/safe_haven_baur_lucey.json` |
| **H6** (Negative shock asymmetry in volatility) | `EGARCH` & `GJR-GARCH` leverage & Crisis vs Normal | `reports/ablation/crisis_vs_normal_metrics.csv` |

## 2. Ablation & Benchmark Forecast Metrics
|      mae |     rmse |   directional_accuracy_pct |   n | commodity   | task       | model                  |   seq_len |   n_features |        qlike |   var_violation_rate |
|---------:|---------:|---------------------------:|----:|:------------|:-----------|:-----------------------|----------:|-------------:|-------------:|---------------------:|
|  3.98451 |  5.06657 |                      60.47 |  43 | gold        | return     | LSTM-Base              |        12 |            5 |   nan        |             nan      |
|  4.02546 |  5.10156 |                      67.44 |  43 | gold        | return     | LSTM-GPR               |        12 |           10 |   nan        |             nan      |
|  4.06365 |  5.14385 |                      27.91 |  43 | gold        | return     | LSTM-Sentiment         |        12 |           13 |   nan        |             nan      |
|  4.01598 |  5.09164 |                      55.81 |  43 | gold        | return     | LSTM-Sentiment-US-only |        12 |            9 |   nan        |             nan      |
|  4.01598 |  5.09164 |                      55.81 |  43 | gold        | return     | LSTM-Sentiment-UK-only |        12 |            9 |   nan        |             nan      |
|  3.93388 |  4.99961 |                      62.79 |  43 | gold        | return     | GPR-LSTM               |        12 |           18 |   nan        |             nan      |
|  3.98999 |  5.06755 |                      60.47 |  43 | gold        | return     | GPR-LSTM-Extended      |        12 |           29 |   nan        |             nan      |
|  5.05823 |  6.48667 |                      65.12 |  43 | gold        | return     | No-Change              |        12 |          nan |   nan        |             nan      |
|  4.17527 |  5.18359 |                      48.84 |  43 | gold        | return     | ARIMA                  |        12 |          nan |   nan        |             nan      |
|  4.34039 |  5.34877 |                      37.21 |  43 | gold        | return     | ARIMAX                 |        12 |          nan |   nan        |             nan      |
|  3.76878 |  4.72015 |                      58.14 |  43 | gold        | return     | XGBoost                |        12 |          nan |   nan        |             nan      |
|  3.75539 |  4.75556 |                      62.79 |  43 | gold        | return     | Transformer            |        12 |          nan |   nan        |             nan      |
|  1.68743 |  2.57243 |                     nan    |  43 | gold        | volatility | LSTM-Base              |        12 |            5 |     0.529202 |             nan      |
|  1.92935 |  2.83805 |                     nan    |  43 | gold        | volatility | LSTM-GPR               |        12 |           10 |     0.774508 |             nan      |
|  1.64441 |  2.51309 |                     nan    |  43 | gold        | volatility | LSTM-Sentiment         |        12 |           13 |     0.490344 |             nan      |
|  1.59234 |  2.36071 |                     nan    |  43 | gold        | volatility | LSTM-Sentiment-US-only |        12 |            9 |     0.38242  |             nan      |
|  1.59234 |  2.36071 |                     nan    |  43 | gold        | volatility | LSTM-Sentiment-UK-only |        12 |            9 |     0.38242  |             nan      |
|  1.98031 |  2.92206 |                     nan    |  43 | gold        | volatility | GPR-LSTM               |        12 |           18 |     0.893315 |             nan      |
|  2.63585 |  3.53951 |                     nan    |  43 | gold        | volatility | GPR-LSTM-Extended      |        12 |           29 |     2.29055  |             nan      |
|  1.75554 |  2.41313 |                     nan    |  43 | gold        | volatility | No-Change              |        12 |          nan |     0.355228 |               0      |
|  1.39297 |  2.10741 |                     nan    |  43 | gold        | volatility | ARIMA                  |        12 |          nan |     0.303816 |               0.0233 |
|  1.51328 |  2.31983 |                     nan    |  43 | gold        | volatility | ARIMAX                 |        12 |          nan |     0.424167 |               0.0465 |
|  1.6423  |  2.55876 |                     nan    |  43 | gold        | volatility | GARCH(1,1)             |        12 |          nan |     0.543966 |               0.0465 |
|  1.6175  |  2.5298  |                     nan    |  43 | gold        | volatility | ARIMA-GARCH            |        12 |          nan |     0.520602 |               0.0465 |
|  3.51328 |  9.34514 |                     nan    |  43 | gold        | volatility | EGARCH(1,1)            |        12 |          nan | 46511.4      |               0.0233 |
|  1.66782 |  2.58776 |                     nan    |  43 | gold        | volatility | GJR-GARCH(1,1)         |        12 |          nan |     0.565437 |               0.0233 |
|  1.41979 |  2.0981  |                     nan    |  43 | gold        | volatility | HAR-RV                 |        12 |          nan |     0.293482 |               0      |
|  1.41355 |  2.14651 |                     nan    |  43 | gold        | volatility | HAR-RV-X               |        12 |          nan |     0.342518 |               0      |
|  1.87814 |  2.67399 |                     nan    |  43 | gold        | volatility | XGBoost                |        12 |          nan |     0.612476 |               0.0465 |
|  2.16083 |  3.12876 |                     nan    |  43 | gold        | volatility | Transformer            |        12 |          nan |     1.25653  |               0.0698 |
|  5.6743  |  7.83444 |                      55    |  40 | oil         | return     | LSTM-Base              |        12 |            5 |   nan        |             nan      |
|  5.84096 |  8.47232 |                      50    |  40 | oil         | return     | LSTM-GPR               |        12 |           10 |   nan        |             nan      |
|  5.65552 |  7.80334 |                      57.5  |  40 | oil         | return     | LSTM-Sentiment         |        12 |           13 |   nan        |             nan      |
|  5.66295 |  7.92589 |                      60    |  40 | oil         | return     | LSTM-Sentiment-US-only |        12 |            9 |   nan        |             nan      |
|  5.66295 |  7.92589 |                      60    |  40 | oil         | return     | LSTM-Sentiment-UK-only |        12 |            9 |   nan        |             nan      |
|  5.69801 |  8.28023 |                      55    |  40 | oil         | return     | GPR-LSTM               |        12 |           18 |   nan        |             nan      |
|  6.6962  |  9.59939 |                      55    |  40 | oil         | return     | GPR-LSTM-Extended      |        12 |           29 |   nan        |             nan      |
|  6.51133 |  8.88908 |                      62.5  |  40 | oil         | return     | No-Change              |        12 |          nan |   nan        |             nan      |
|  5.52695 |  7.53363 |                      67.5  |  40 | oil         | return     | ARIMA                  |        12 |          nan |   nan        |             nan      |
|  5.95008 |  7.92041 |                      62.5  |  40 | oil         | return     | ARIMAX                 |        12 |          nan |   nan        |             nan      |
| 10.8631  | 13.4519  |                      55    |  40 | oil         | return     | XGBoost                |        12 |          nan |   nan        |             nan      |
|  5.95564 |  8.76469 |                      55    |  40 | oil         | return     | Transformer            |        12 |          nan |   nan        |             nan      |
|  2.96558 |  5.17941 |                     nan    |  43 | oil         | volatility | LSTM-Base              |        12 |            5 |     0.636986 |             nan      |
|  5.40147 |  6.36224 |                     nan    |  43 | oil         | volatility | LSTM-GPR               |        12 |           10 |     0.545684 |             nan      |
|  3.13584 |  4.90123 |                     nan    |  43 | oil         | volatility | LSTM-Sentiment         |        12 |           13 |     0.432951 |             nan      |
|  3.01508 |  5.17535 |                     nan    |  43 | oil         | volatility | LSTM-Sentiment-US-only |        12 |            9 |     0.622674 |             nan      |
|  3.01508 |  5.17535 |                     nan    |  43 | oil         | volatility | LSTM-Sentiment-UK-only |        12 |            9 |     0.622674 |             nan      |
|  3.91936 |  5.60924 |                     nan    |  43 | oil         | volatility | GPR-LSTM               |        12 |           18 |     0.580344 |             nan      |
|  4.41963 |  5.44001 |                     nan    |  43 | oil         | volatility | GPR-LSTM-Extended      |        12 |           29 |     0.385271 |             nan      |
|  3.00367 |  4.63561 |                     nan    |  43 | oil         | volatility | No-Change              |        12 |          nan |     0.383816 |               0      |
|  2.82793 |  4.19405 |                     nan    |  43 | oil         | volatility | ARIMA                  |        12 |          nan |     0.319778 |               0      |
|  3.14985 |  4.66217 |                     nan    |  43 | oil         | volatility | ARIMAX                 |        12 |          nan |     0.47387  |               0      |
|  3.66607 |  6.03205 |                     nan    |  43 | oil         | volatility | GARCH(1,1)             |        12 |          nan |     1.03791  |               0      |
|  3.55    |  5.90542 |                     nan    |  43 | oil         | volatility | ARIMA-GARCH            |        12 |          nan |     1.13876  |               0      |
|  3.58147 |  5.91614 |                     nan    |  43 | oil         | volatility | EGARCH(1,1)            |        12 |          nan |     1.12082  |               0      |
|  3.63543 |  5.8989  |                     nan    |  43 | oil         | volatility | GJR-GARCH(1,1)         |        12 |          nan |     1.15719  |               0      |
|  2.90808 |  4.21261 |                     nan    |  43 | oil         | volatility | HAR-RV                 |        12 |          nan |     0.306824 |               0      |
|  3.01881 |  4.50286 |                     nan    |  43 | oil         | volatility | HAR-RV-X               |        12 |          nan |     0.392982 |               0      |
| 12.4204  | 13.2494  |                     nan    |  43 | oil         | volatility | XGBoost                |        12 |          nan |     0.97137  |               0      |
|  4.81969 |  5.76182 |                     nan    |  43 | oil         | volatility | Transformer            |        12 |          nan |     0.412735 |               0      |

## 3. Diebold-Mariano & Clark-West Tests
| commodity   | task       | model                  | baseline   |   dm_stat |   dm_pvalue |   cw_stat |   cw_pvalue |
|:------------|:-----------|:-----------------------|:-----------|----------:|------------:|----------:|------------:|
| gold        | return     | LSTM-GPR               | LSTM-Base  |    0.5926 |      0.5566 |   -0.5063 |      0.6937 |
| gold        | return     | LSTM-Sentiment         | LSTM-Base  |    1.4851 |      0.145  |   -1.3939 |      0.9183 |
| gold        | return     | LSTM-Sentiment-US-only | LSTM-Base  |    0.6059 |      0.5479 |   -0.5437 |      0.7067 |
| gold        | return     | LSTM-Sentiment-UK-only | LSTM-Base  |    0.6059 |      0.5479 |   -0.5437 |      0.7067 |
| gold        | return     | GPR-LSTM               | LSTM-Base  |   -0.9244 |      0.3606 |    1.088  |      0.1383 |
| gold        | return     | GPR-LSTM-Extended      | LSTM-Base  |    0.0117 |      0.9907 |    0.1228 |      0.4511 |
| gold        | return     | Transformer            | LSTM-Base  |   -1.8699 |      0.0685 |  nan      |    nan      |
| gold        | return     | XGBoost                | LSTM-Base  |   -1.1218 |      0.2683 |  nan      |    nan      |
| gold        | return     | No-Change              | LSTM-Base  |    1.2743 |      0.2096 |  nan      |    nan      |
| gold        | return     | ARIMA                  | LSTM-Base  |    1.1367 |      0.2621 |  nan      |    nan      |
| gold        | return     | ARIMAX                 | LSTM-Base  |    1.9684 |      0.0556 |  nan      |    nan      |
| gold        | volatility | LSTM-GPR               | LSTM-Base  |    3.6408 |      0.0007 |   -3.7236 |      0.9999 |
| gold        | volatility | LSTM-Sentiment         | LSTM-Base  |   -1.8993 |      0.0644 |    2.338  |      0.0097 |
| gold        | volatility | LSTM-Sentiment-US-only | LSTM-Base  |   -2.4346 |      0.0192 |    2.9237 |      0.0017 |
| gold        | volatility | LSTM-Sentiment-UK-only | LSTM-Base  |   -2.4346 |      0.0192 |    2.9237 |      0.0017 |
| gold        | volatility | GPR-LSTM               | LSTM-Base  |    3.4911 |      0.0011 |   -3.5093 |      0.9998 |
| gold        | volatility | GPR-LSTM-Extended      | LSTM-Base  |    4.4113 |      0.0001 |   -2.7049 |      0.9966 |
| gold        | volatility | Transformer            | LSTM-Base  |    3.5663 |      0.0009 |  nan      |    nan      |
| gold        | volatility | XGBoost                | LSTM-Base  |    1.9335 |      0.0599 |  nan      |    nan      |
| gold        | volatility | No-Change              | LSTM-Base  |   -1.3025 |      0.1998 |  nan      |    nan      |
| gold        | volatility | ARIMA                  | LSTM-Base  |   -2.267  |      0.0286 |  nan      |    nan      |
| gold        | volatility | ARIMAX                 | LSTM-Base  |   -1.2468 |      0.2194 |  nan      |    nan      |
| gold        | volatility | GARCH(1,1)             | LSTM-Base  |    0.3994 |      0.6916 |  nan      |    nan      |
| gold        | volatility | ARIMA-GARCH            | LSTM-Base  |   -0.2646 |      0.7926 |  nan      |    nan      |
| gold        | volatility | EGARCH(1,1)            | LSTM-Base  |    1.4146 |      0.1646 |  nan      |    nan      |
| gold        | volatility | GJR-GARCH(1,1)         | LSTM-Base  |    0.9075 |      0.3693 |  nan      |    nan      |
| gold        | volatility | HAR-RV                 | LSTM-Base  |   -2.3462 |      0.0238 |  nan      |    nan      |
| gold        | volatility | HAR-RV-X               | LSTM-Base  |   -1.9472 |      0.0582 |  nan      |    nan      |
| oil         | return     | LSTM-GPR               | LSTM-Base  |    1.7327 |      0.0911 |   -0.6766 |      0.7507 |
| oil         | return     | LSTM-Sentiment         | LSTM-Base  |   -1.1151 |      0.2716 |    1.2166 |      0.1119 |
| oil         | return     | LSTM-Sentiment-US-only | LSTM-Base  |    1.1408 |      0.2609 |   -0.9487 |      0.8286 |
| oil         | return     | LSTM-Sentiment-UK-only | LSTM-Base  |    1.1408 |      0.2609 |   -0.9487 |      0.8286 |
| oil         | return     | GPR-LSTM               | LSTM-Base  |    1.5695 |      0.1246 |   -0.4072 |      0.6581 |
| oil         | return     | GPR-LSTM-Extended      | LSTM-Base  |    2.6832 |      0.0106 |   -0.8911 |      0.8136 |
| oil         | return     | Transformer            | LSTM-Base  |    2.0317 |      0.049  |  nan      |    nan      |
| oil         | return     | XGBoost                | LSTM-Base  |    4.3045 |      0.0001 |  nan      |    nan      |
| oil         | return     | No-Change              | LSTM-Base  |    0.9296 |      0.3583 |  nan      |    nan      |
| oil         | return     | ARIMA                  | LSTM-Base  |   -0.7744 |      0.4434 |  nan      |    nan      |
| oil         | return     | ARIMAX                 | LSTM-Base  |    0.2167 |      0.8296 |  nan      |    nan      |
| oil         | volatility | LSTM-GPR               | LSTM-Base  |   -0.4086 |      0.6849 |    1.4903 |      0.0681 |
| oil         | volatility | LSTM-Sentiment         | LSTM-Base  |   -1.5866 |      0.1201 |    1.7464 |      0.0404 |
| oil         | volatility | LSTM-Sentiment-US-only | LSTM-Base  |   -0.7235 |      0.4734 |    0.4264 |      0.3349 |
| oil         | volatility | LSTM-Sentiment-UK-only | LSTM-Base  |   -0.7235 |      0.4734 |    0.4264 |      0.3349 |
| oil         | volatility | GPR-LSTM               | LSTM-Base  |   -0.4013 |      0.6902 |    1.0968 |      0.1364 |
| oil         | volatility | GPR-LSTM-Extended      | LSTM-Base  |   -0.9517 |      0.3467 |    1.8996 |      0.0287 |
| oil         | volatility | Transformer            | LSTM-Base  |   -0.814  |      0.4202 |  nan      |    nan      |
| oil         | volatility | XGBoost                | LSTM-Base  |    0.9374 |      0.3539 |  nan      |    nan      |
| oil         | volatility | No-Change              | LSTM-Base  |   -1.1003 |      0.2775 |  nan      |    nan      |
| oil         | volatility | ARIMA                  | LSTM-Base  |   -1.3721 |      0.1773 |  nan      |    nan      |
| oil         | volatility | ARIMAX                 | LSTM-Base  |   -0.6241 |      0.5359 |  nan      |    nan      |
| oil         | volatility | GARCH(1,1)             | LSTM-Base  |    2.04   |      0.0477 |  nan      |    nan      |
| oil         | volatility | ARIMA-GARCH            | LSTM-Base  |    2.1023 |      0.0416 |  nan      |    nan      |
| oil         | volatility | EGARCH(1,1)            | LSTM-Base  |    1.6925 |      0.098  |  nan      |    nan      |
| oil         | volatility | GJR-GARCH(1,1)         | LSTM-Base  |    1.929  |      0.0605 |  nan      |    nan      |
| oil         | volatility | HAR-RV                 | LSTM-Base  |   -1.4311 |      0.1598 |  nan      |    nan      |
| oil         | volatility | HAR-RV-X               | LSTM-Base  |   -1.1995 |      0.237  |  nan      |    nan      |

## 4. Geopolitical Event Study [-2, +2 Months]
| event                   | anchor_date   | category               |   gold_cum_ret_pct_event_to_post |   oil_cum_ret_pct_event_to_post |   gpr_at_anchor |   gpr_peak_in_window |   us_sent_mean_window |   uk_sent_mean_window |
|:------------------------|:--------------|:-----------------------|---------------------------------:|--------------------------------:|----------------:|---------------------:|----------------------:|----------------------:|
| Arab_Spring_Libya       | 2011-02-01    | geopolitical_conflict  |                           0.3859 |                         23.9125 |          90.014 |              136.888 |                   nan |                   nan |
| Iran_Sanctions_2012     | 2012-01-01    | geopolitical_sanctions |                          -0.8217 |                          6.5766 |          79.635 |               92.446 |                   nan |                   nan |
| US_JCPOA_Exit           | 2018-05-01    | geopolitical_sanctions |                          -7.9285 |                          5.3653 |         125.667 |              125.667 |                   nan |                   nan |
| Russia_Ukraine_Invasion | 2022-02-01    | geopolitical_conflict  |                           6.4403 |                         25.1881 |         216.159 |              318.955 |                   nan |                   nan |
| Middle_East_Red_Sea     | 2023-10-01    | geopolitical_conflict  |                           6.5447 |                        -21.4061 |         197.887 |              197.887 |                   nan |                   nan |
| Hormuz_Conflict_2026    | 2026-03-01    | geopolitical_conflict  |                           0.16   |                         51.8611 |         330.177 |              330.177 |                   nan |                   nan |
