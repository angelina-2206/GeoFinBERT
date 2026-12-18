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
|      mae |     rmse |   directional_accuracy_pct |   n | commodity   | task       | model                         |   seq_len |   n_features |      qlike |   var_violation_rate |
|---------:|---------:|---------------------------:|----:|:------------|:-----------|:------------------------------|----------:|-------------:|-----------:|---------------------:|
|  3.98451 |  5.06657 |                      60.47 |  43 | gold        | return     | LSTM-Base                     |        12 |            5 | nan        |             nan      |
|  4.02546 |  5.10156 |                      67.44 |  43 | gold        | return     | LSTM-GPR                      |        12 |           10 | nan        |             nan      |
|  4.06365 |  5.14385 |                      27.91 |  43 | gold        | return     | LSTM-Sentiment                |        12 |           13 | nan        |             nan      |
|  4.01598 |  5.09164 |                      55.81 |  43 | gold        | return     | LSTM-Sentiment-US-only        |        12 |            9 | nan        |             nan      |
|  4.01598 |  5.09164 |                      55.81 |  43 | gold        | return     | LSTM-Sentiment-UK-only        |        12 |            9 | nan        |             nan      |
|  3.93388 |  4.99961 |                      62.79 |  43 | gold        | return     | GPR-LSTM                      |        12 |           18 | nan        |             nan      |
|  3.98999 |  5.06755 |                      60.47 |  43 | gold        | return     | GPR-LSTM-Extended             |        12 |           29 | nan        |             nan      |
|  4.0702  |  5.15258 |                      30.23 |  43 | gold        | return     | LSTM-Sentiment-MatchedControl |        12 |           13 | nan        |             nan      |
|  5.05823 |  6.48667 |                      65.12 |  43 | gold        | return     | No-Change                     |        12 |          nan | nan        |             nan      |
|  4.17527 |  5.18359 |                      48.84 |  43 | gold        | return     | ARIMA                         |        12 |          nan | nan        |             nan      |
|  4.34039 |  5.34877 |                      37.21 |  43 | gold        | return     | ARIMAX                        |        12 |          nan | nan        |             nan      |
|  3.76878 |  4.72015 |                      58.14 |  43 | gold        | return     | XGBoost                       |        12 |          nan | nan        |             nan      |
|  3.75539 |  4.75556 |                      62.79 |  43 | gold        | return     | Transformer                   |        12 |          nan | nan        |             nan      |
|  1.68743 |  2.57243 |                     nan    |  43 | gold        | volatility | LSTM-Base                     |        12 |            5 |   0.529202 |             nan      |
|  1.92935 |  2.83805 |                     nan    |  43 | gold        | volatility | LSTM-GPR                      |        12 |           10 |   0.774508 |             nan      |
|  1.64441 |  2.51309 |                     nan    |  43 | gold        | volatility | LSTM-Sentiment                |        12 |           13 |   0.490344 |             nan      |
|  1.59234 |  2.36071 |                     nan    |  43 | gold        | volatility | LSTM-Sentiment-US-only        |        12 |            9 |   0.38242  |             nan      |
|  1.59234 |  2.36071 |                     nan    |  43 | gold        | volatility | LSTM-Sentiment-UK-only        |        12 |            9 |   0.38242  |             nan      |
|  1.98031 |  2.92206 |                     nan    |  43 | gold        | volatility | GPR-LSTM                      |        12 |           18 |   0.893315 |             nan      |
|  2.63585 |  3.53951 |                     nan    |  43 | gold        | volatility | GPR-LSTM-Extended             |        12 |           29 |   2.29055  |             nan      |
|  1.64413 |  2.51277 |                     nan    |  43 | gold        | volatility | LSTM-Sentiment-MatchedControl |        12 |           13 |   0.489837 |             nan      |
|  1.75554 |  2.41313 |                     nan    |  43 | gold        | volatility | No-Change                     |        12 |          nan | nan        |               0      |
|  1.39297 |  2.10741 |                     nan    |  43 | gold        | volatility | ARIMA                         |        12 |          nan | nan        |               0.0233 |
|  1.51328 |  2.31983 |                     nan    |  43 | gold        | volatility | ARIMAX                        |        12 |          nan | nan        |               0.0465 |
|  1.6423  |  2.55876 |                     nan    |  43 | gold        | volatility | GARCH(1,1)                    |        12 |          nan |   0.543966 |               0.0465 |
|  1.6175  |  2.5298  |                     nan    |  43 | gold        | volatility | ARIMA-GARCH                   |        12 |          nan |   0.520602 |               0.0465 |
|  2.0178  |  3.42592 |                     nan    |  43 | gold        | volatility | EGARCH(1,1)                   |        12 |          nan |   0.73359  |               0.0233 |
|  1.66782 |  2.58776 |                     nan    |  43 | gold        | volatility | GJR-GARCH(1,1)                |        12 |          nan |   0.565437 |               0.0233 |
|  1.41553 |  2.09393 |                     nan    |  43 | gold        | volatility | HAR-RV                        |        12 |          nan |   0.287869 |               0      |
|  1.40586 |  2.11874 |                     nan    |  43 | gold        | volatility | HAR-RV-X                      |        12 |          nan |   0.309961 |               0      |
|  1.87814 |  2.67399 |                     nan    |  43 | gold        | volatility | XGBoost                       |        12 |          nan | nan        |               0.0465 |
|  2.16083 |  3.12876 |                     nan    |  43 | gold        | volatility | Transformer                   |        12 |          nan |   1.25653  |               0.0698 |
|  5.6743  |  7.83444 |                      55    |  40 | oil         | return     | LSTM-Base                     |        12 |            5 | nan        |             nan      |
|  5.84096 |  8.47232 |                      50    |  40 | oil         | return     | LSTM-GPR                      |        12 |           10 | nan        |             nan      |
|  5.65552 |  7.80334 |                      57.5  |  40 | oil         | return     | LSTM-Sentiment                |        12 |           13 | nan        |             nan      |
|  5.66295 |  7.92589 |                      60    |  40 | oil         | return     | LSTM-Sentiment-US-only        |        12 |            9 | nan        |             nan      |
|  5.66295 |  7.92589 |                      60    |  40 | oil         | return     | LSTM-Sentiment-UK-only        |        12 |            9 | nan        |             nan      |
|  5.69801 |  8.28023 |                      55    |  40 | oil         | return     | GPR-LSTM                      |        12 |           18 | nan        |             nan      |
|  6.6962  |  9.59939 |                      55    |  40 | oil         | return     | GPR-LSTM-Extended             |        12 |           29 | nan        |             nan      |
|  5.64072 |  7.83443 |                      57.5  |  40 | oil         | return     | LSTM-Sentiment-MatchedControl |        12 |           13 | nan        |             nan      |
|  6.51133 |  8.88908 |                      62.5  |  40 | oil         | return     | No-Change                     |        12 |          nan | nan        |             nan      |
|  5.52695 |  7.53363 |                      67.5  |  40 | oil         | return     | ARIMA                         |        12 |          nan | nan        |             nan      |
|  5.95008 |  7.92041 |                      62.5  |  40 | oil         | return     | ARIMAX                        |        12 |          nan | nan        |             nan      |
| 10.8631  | 13.4519  |                      55    |  40 | oil         | return     | XGBoost                       |        12 |          nan | nan        |             nan      |
|  5.95564 |  8.76469 |                      55    |  40 | oil         | return     | Transformer                   |        12 |          nan | nan        |             nan      |
|  2.96558 |  5.17941 |                     nan    |  43 | oil         | volatility | LSTM-Base                     |        12 |            5 |   0.636986 |             nan      |
|  5.40147 |  6.36224 |                     nan    |  43 | oil         | volatility | LSTM-GPR                      |        12 |           10 |   0.545684 |             nan      |
|  3.13584 |  4.90123 |                     nan    |  43 | oil         | volatility | LSTM-Sentiment                |        12 |           13 |   0.432951 |             nan      |
|  3.01508 |  5.17535 |                     nan    |  43 | oil         | volatility | LSTM-Sentiment-US-only        |        12 |            9 |   0.622674 |             nan      |
|  3.01508 |  5.17535 |                     nan    |  43 | oil         | volatility | LSTM-Sentiment-UK-only        |        12 |            9 |   0.622674 |             nan      |
|  3.91936 |  5.60924 |                     nan    |  43 | oil         | volatility | GPR-LSTM                      |        12 |           18 |   0.580344 |             nan      |
|  4.41963 |  5.44001 |                     nan    |  43 | oil         | volatility | GPR-LSTM-Extended             |        12 |           29 |   0.385271 |             nan      |
|  3.141   |  4.90959 |                     nan    |  43 | oil         | volatility | LSTM-Sentiment-MatchedControl |        12 |           13 |   0.43537  |             nan      |
|  3.00367 |  4.63561 |                     nan    |  43 | oil         | volatility | No-Change                     |        12 |          nan | nan        |               0      |
|  2.82793 |  4.19405 |                     nan    |  43 | oil         | volatility | ARIMA                         |        12 |          nan | nan        |               0      |
|  3.14985 |  4.66217 |                     nan    |  43 | oil         | volatility | ARIMAX                        |        12 |          nan | nan        |               0      |
|  3.66607 |  6.03205 |                     nan    |  43 | oil         | volatility | GARCH(1,1)                    |        12 |          nan |   1.03791  |               0      |
|  3.55    |  5.90542 |                     nan    |  43 | oil         | volatility | ARIMA-GARCH                   |        12 |          nan |   1.13876  |               0      |
|  3.58147 |  5.91614 |                     nan    |  43 | oil         | volatility | EGARCH(1,1)                   |        12 |          nan |   1.12082  |               0      |
|  3.63543 |  5.8989  |                     nan    |  43 | oil         | volatility | GJR-GARCH(1,1)                |        12 |          nan |   1.15719  |               0      |
|  2.88192 |  4.25912 |                     nan    |  43 | oil         | volatility | HAR-RV                        |        12 |          nan |   0.311968 |               0      |
|  2.9779  |  4.36349 |                     nan    |  43 | oil         | volatility | HAR-RV-X                      |        12 |          nan |   0.331175 |               0      |
| 12.4204  | 13.2494  |                     nan    |  43 | oil         | volatility | XGBoost                       |        12 |          nan | nan        |               0      |
|  4.81969 |  5.76182 |                     nan    |  43 | oil         | volatility | Transformer                   |        12 |          nan |   0.412735 |               0      |

## 3. Diebold-Mariano & Clark-West Tests
| commodity   | task       | model                         | baseline   | loss_fn   |   dm_stat |   dm_pvalue |   dm_stat_plain |   dm_pvalue_plain | dm_var_type                |   cw_stat |   cw_pvalue |
|:------------|:-----------|:------------------------------|:-----------|:----------|----------:|------------:|----------------:|------------------:|:---------------------------|----------:|------------:|
| gold        | return     | LSTM-GPR                      | LSTM-Base  | mse       |    0.6384 |      0.5267 |          0.5926 |            0.5566 | Newey-West HAC (maxlags=1) |   -0.5435 |      0.7066 |
| gold        | return     | LSTM-Sentiment                | LSTM-Base  | mse       |    1.6015 |      0.1168 |          1.4851 |            0.145  | Newey-West HAC (maxlags=1) |   -1.5027 |      0.9335 |
| gold        | return     | LSTM-Sentiment-US-only        | LSTM-Base  | mse       |    0.6294 |      0.5325 |          0.6059 |            0.5479 | Newey-West HAC (maxlags=1) |   -0.5652 |      0.714  |
| gold        | return     | LSTM-Sentiment-UK-only        | LSTM-Base  | mse       |    0.6294 |      0.5325 |          0.6059 |            0.5479 | Newey-West HAC (maxlags=1) |   -0.5652 |      0.714  |
| gold        | return     | GPR-LSTM                      | LSTM-Base  | mse       |   -0.946  |      0.3496 |         -0.9244 |            0.3606 | Newey-West HAC (maxlags=1) |    1.1106 |      0.1334 |
| gold        | return     | GPR-LSTM-Extended             | LSTM-Base  | mse       |    0.0122 |      0.9903 |          0.0117 |            0.9907 | Newey-West HAC (maxlags=1) |    0.1272 |      0.4494 |
| gold        | return     | LSTM-Sentiment-MatchedControl | LSTM-Base  | mse       |    1.8776 |      0.0674 |          1.732  |            0.0906 | Newey-West HAC (maxlags=1) |   -1.7733 |      0.9619 |
| gold        | return     | Transformer                   | LSTM-Base  | mse       |   -1.739  |      0.0894 |         -1.8699 |            0.0685 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | return     | XGBoost                       | LSTM-Base  | mse       |   -1.0599 |      0.2952 |         -1.1218 |            0.2683 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | return     | No-Change                     | LSTM-Base  | mse       |    1.44   |      0.1573 |          1.2743 |            0.2096 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | return     | ARIMA                         | LSTM-Base  | mse       |    1.1943 |      0.2391 |          1.1367 |            0.2621 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | return     | ARIMAX                        | LSTM-Base  | mse       |    1.6903 |      0.0984 |          1.9684 |            0.0556 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | return     | LSTM-Base                     | No-Change  | mse       |   -1.44   |      0.1573 |         -1.2743 |            0.2096 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | return     | LSTM-GPR                      | No-Change  | mse       |   -1.4484 |      0.1549 |         -1.2896 |            0.2043 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | return     | LSTM-Sentiment                | No-Change  | mse       |   -1.3997 |      0.1689 |         -1.2454 |            0.2199 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | return     | LSTM-Sentiment-US-only        | No-Change  | mse       |   -1.4428 |      0.1565 |         -1.2818 |            0.2069 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | return     | LSTM-Sentiment-UK-only        | No-Change  | mse       |   -1.4428 |      0.1565 |         -1.2818 |            0.2069 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | return     | GPR-LSTM                      | No-Change  | mse       |   -1.5556 |      0.1273 |         -1.3827 |            0.1741 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | return     | GPR-LSTM-Extended             | No-Change  | mse       |   -1.4996 |      0.1412 |         -1.3373 |            0.1883 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | return     | LSTM-Sentiment-MatchedControl | No-Change  | mse       |   -1.3886 |      0.1723 |         -1.2353 |            0.2236 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | return     | Transformer                   | No-Change  | mse       |   -1.7897 |      0.0807 |         -1.5912 |            0.1191 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | return     | XGBoost                       | No-Change  | mse       |   -1.7574 |      0.0861 |         -1.5653 |            0.125  | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | return     | ARIMA                         | No-Change  | mse       |   -1.2975 |      0.2015 |         -1.1303 |            0.2648 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | return     | ARIMAX                        | No-Change  | mse       |   -1.2177 |      0.2301 |         -1.0531 |            0.2983 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | LSTM-GPR                      | LSTM-Base  | qlike     |    3.0913 |      0.0035 |          3.6408 |            0.0007 | Newey-West HAC (maxlags=1) |   -3.1195 |      0.9991 |
| gold        | volatility | LSTM-Sentiment                | LSTM-Base  | qlike     |   -1.5411 |      0.1308 |         -1.8993 |            0.0644 | Newey-West HAC (maxlags=1) |    1.8591 |      0.0315 |
| gold        | volatility | LSTM-Sentiment-US-only        | LSTM-Base  | qlike     |   -2.0732 |      0.0443 |         -2.4346 |            0.0192 | Newey-West HAC (maxlags=1) |    2.3608 |      0.0091 |
| gold        | volatility | LSTM-Sentiment-UK-only        | LSTM-Base  | qlike     |   -2.0732 |      0.0443 |         -2.4346 |            0.0192 | Newey-West HAC (maxlags=1) |    2.3608 |      0.0091 |
| gold        | volatility | GPR-LSTM                      | LSTM-Base  | qlike     |    2.9669 |      0.0049 |          3.4911 |            0.0011 | Newey-West HAC (maxlags=1) |   -2.9212 |      0.9983 |
| gold        | volatility | GPR-LSTM-Extended             | LSTM-Base  | qlike     |    3.7638 |      0.0005 |          4.4113 |            0.0001 | Newey-West HAC (maxlags=1) |   -2.2374 |      0.9874 |
| gold        | volatility | LSTM-Sentiment-MatchedControl | LSTM-Base  | qlike     |   -1.559  |      0.1265 |         -1.9217 |            0.0614 | Newey-West HAC (maxlags=1) |    1.8742 |      0.0305 |
| gold        | volatility | Transformer                   | LSTM-Base  | qlike     |    3.2485 |      0.0023 |          3.5663 |            0.0009 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | XGBoost                       | LSTM-Base  | mse       |    1.8463 |      0.0719 |          1.8883 |            0.0659 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | No-Change                     | LSTM-Base  | mse       |   -0.6012 |      0.5509 |         -0.5444 |            0.589  | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | ARIMA                         | LSTM-Base  | mse       |   -1.83   |      0.0743 |         -2.269  |            0.0285 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | ARIMAX                        | LSTM-Base  | mse       |   -1.3427 |      0.1866 |         -1.5744 |            0.1229 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | GARCH(1,1)                    | LSTM-Base  | qlike     |    0.376  |      0.7088 |          0.3994 |            0.6916 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | ARIMA-GARCH                   | LSTM-Base  | qlike     |   -0.2478 |      0.8055 |         -0.2646 |            0.7926 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | EGARCH(1,1)                   | LSTM-Base  | qlike     |    1.2434 |      0.2206 |          1.0584 |            0.2959 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | GJR-GARCH(1,1)                | LSTM-Base  | qlike     |    0.8563 |      0.3967 |          0.9075 |            0.3693 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | HAR-RV                        | LSTM-Base  | qlike     |   -2.0438 |      0.0473 |         -2.4333 |            0.0193 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | HAR-RV-X                      | LSTM-Base  | qlike     |   -1.9526 |      0.0576 |         -2.3579 |            0.0231 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | LSTM-Base                     | No-Change  | mse       |    0.6012 |      0.5509 |          0.5444 |            0.589  | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | LSTM-GPR                      | No-Change  | mse       |    1.4007 |      0.1687 |          1.3418 |            0.1869 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | LSTM-Sentiment                | No-Change  | mse       |    0.4105 |      0.6835 |          0.3583 |            0.7219 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | LSTM-Sentiment-US-only        | No-Change  | mse       |   -0.2512 |      0.8029 |         -0.2063 |            0.8375 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | LSTM-Sentiment-UK-only        | No-Change  | mse       |   -0.2512 |      0.8029 |         -0.2063 |            0.8375 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | GPR-LSTM                      | No-Change  | mse       |    1.5446 |      0.1299 |          1.5206 |            0.1359 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | GPR-LSTM-Extended             | No-Change  | mse       |    2.6563 |      0.0111 |          2.8456 |            0.0068 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | LSTM-Sentiment-MatchedControl | No-Change  | mse       |    0.4095 |      0.6843 |          0.3573 |            0.7226 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | Transformer                   | No-Change  | mse       |    2.062  |      0.0454 |          2.127  |            0.0393 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | XGBoost                       | No-Change  | mse       |    0.9704 |      0.3374 |          0.9232 |            0.3612 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | ARIMA                         | No-Change  | mse       |   -2.2007 |      0.0333 |         -1.5138 |            0.1376 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | ARIMAX                        | No-Change  | mse       |   -0.5707 |      0.5712 |         -0.4144 |            0.6807 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | GARCH(1,1)                    | No-Change  | mse       |    0.517  |      0.6079 |          0.473  |            0.6387 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | ARIMA-GARCH                   | No-Change  | mse       |    0.4261 |      0.6722 |          0.386  |            0.7015 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | EGARCH(1,1)                   | No-Change  | mse       |    1.4428 |      0.1565 |          1.4383 |            0.1577 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | GJR-GARCH(1,1)                | No-Change  | mse       |    0.6141 |      0.5425 |          0.5624 |            0.5769 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | HAR-RV                        | No-Change  | mse       |   -2.267  |      0.0286 |         -1.6003 |            0.117  | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| gold        | volatility | HAR-RV-X                      | No-Change  | mse       |   -1.8693 |      0.0686 |         -1.3735 |            0.1769 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | LSTM-GPR                      | LSTM-Base  | mse       |    1.4999 |      0.1417 |          1.7327 |            0.0911 | Newey-West HAC (maxlags=1) |   -0.5859 |      0.721  |
| oil         | return     | LSTM-Sentiment                | LSTM-Base  | mse       |   -0.9744 |      0.3358 |         -1.1151 |            0.2716 | Newey-West HAC (maxlags=1) |    1.0602 |      0.1445 |
| oil         | return     | LSTM-Sentiment-US-only        | LSTM-Base  | mse       |    1.0006 |      0.3232 |          1.1408 |            0.2609 | Newey-West HAC (maxlags=1) |   -0.8319 |      0.7973 |
| oil         | return     | LSTM-Sentiment-UK-only        | LSTM-Base  | mse       |    1.0006 |      0.3232 |          1.1408 |            0.2609 | Newey-West HAC (maxlags=1) |   -0.8319 |      0.7973 |
| oil         | return     | GPR-LSTM                      | LSTM-Base  | mse       |    1.4179 |      0.1642 |          1.5695 |            0.1246 | Newey-West HAC (maxlags=1) |   -0.3659 |      0.6428 |
| oil         | return     | GPR-LSTM-Extended             | LSTM-Base  | mse       |    2.3282 |      0.0252 |          2.6832 |            0.0106 | Newey-West HAC (maxlags=1) |   -0.7771 |      0.7814 |
| oil         | return     | LSTM-Sentiment-MatchedControl | LSTM-Base  | mse       |   -0.0003 |      0.9998 |         -0.0003 |            0.9998 | Newey-West HAC (maxlags=1) |    0.2137 |      0.4154 |
| oil         | return     | Transformer                   | LSTM-Base  | mse       |    1.7591 |      0.0864 |          2.0317 |            0.049  | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | XGBoost                       | LSTM-Base  | mse       |    4.1908 |      0.0002 |          4.3045 |            0.0001 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | No-Change                     | LSTM-Base  | mse       |    1.2127 |      0.2325 |          0.9296 |            0.3583 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | ARIMA                         | LSTM-Base  | mse       |   -0.7338 |      0.4675 |         -0.7744 |            0.4434 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | ARIMAX                        | LSTM-Base  | mse       |    0.2146 |      0.8312 |          0.2167 |            0.8296 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | LSTM-Base                     | No-Change  | mse       |   -1.2127 |      0.2325 |         -0.9296 |            0.3583 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | LSTM-GPR                      | No-Change  | mse       |   -0.4211 |      0.676  |         -0.3373 |            0.7377 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | LSTM-Sentiment                | No-Change  | mse       |   -1.2508 |      0.2185 |         -0.959  |            0.3435 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | LSTM-Sentiment-US-only        | No-Change  | mse       |   -1.0786 |      0.2874 |         -0.8323 |            0.4103 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | LSTM-Sentiment-UK-only        | No-Change  | mse       |   -1.0786 |      0.2874 |         -0.8323 |            0.4103 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | GPR-LSTM                      | No-Change  | mse       |   -0.6555 |      0.516  |         -0.5149 |            0.6096 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | GPR-LSTM-Extended             | No-Change  | mse       |    0.5997 |      0.5522 |          0.5213 |            0.6051 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | LSTM-Sentiment-MatchedControl | No-Change  | mse       |   -1.2047 |      0.2356 |         -0.9261 |            0.3601 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | Transformer                   | No-Change  | mse       |   -0.1169 |      0.9075 |         -0.0964 |            0.9237 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | XGBoost                       | No-Change  | mse       |    2.9243 |      0.0057 |          2.669  |            0.011  | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | ARIMA                         | No-Change  | mse       |   -1.8755 |      0.0682 |         -1.3177 |            0.1953 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | return     | ARIMAX                        | No-Change  | mse       |   -1.3495 |      0.1849 |         -1.0102 |            0.3186 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | LSTM-GPR                      | LSTM-Base  | qlike     |   -0.3606 |      0.7202 |         -0.4086 |            0.6849 | Newey-West HAC (maxlags=1) |    1.3319 |      0.0914 |
| oil         | volatility | LSTM-Sentiment                | LSTM-Base  | qlike     |   -1.3362 |      0.1887 |         -1.5866 |            0.1201 | Newey-West HAC (maxlags=1) |    1.4595 |      0.0722 |
| oil         | volatility | LSTM-Sentiment-US-only        | LSTM-Base  | qlike     |   -0.8244 |      0.4144 |         -0.7235 |            0.4734 | Newey-West HAC (maxlags=1) |    0.4562 |      0.3241 |
| oil         | volatility | LSTM-Sentiment-UK-only        | LSTM-Base  | qlike     |   -0.8244 |      0.4144 |         -0.7235 |            0.4734 | Newey-West HAC (maxlags=1) |    0.4562 |      0.3241 |
| oil         | volatility | GPR-LSTM                      | LSTM-Base  | qlike     |   -0.3915 |      0.6974 |         -0.4013 |            0.6902 | Newey-West HAC (maxlags=1) |    1.0462 |      0.1477 |
| oil         | volatility | GPR-LSTM-Extended             | LSTM-Base  | qlike     |   -0.8119 |      0.4214 |         -0.9517 |            0.3467 | Newey-West HAC (maxlags=1) |    1.616  |      0.053  |
| oil         | volatility | LSTM-Sentiment-MatchedControl | LSTM-Base  | qlike     |   -1.334  |      0.1894 |         -1.5825 |            0.121  | Newey-West HAC (maxlags=1) |    1.4581 |      0.0724 |
| oil         | volatility | Transformer                   | LSTM-Base  | qlike     |   -0.693  |      0.4921 |         -0.814  |            0.4202 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | XGBoost                       | LSTM-Base  | mse       |    4.958  |      0      |          6.1447 |            0      | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | No-Change                     | LSTM-Base  | mse       |   -0.5365 |      0.5944 |         -0.514  |            0.61   | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | ARIMA                         | LSTM-Base  | mse       |   -0.8955 |      0.3756 |         -0.9938 |            0.326  | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | ARIMAX                        | LSTM-Base  | mse       |   -0.5992 |      0.5523 |         -0.7199 |            0.4756 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | GARCH(1,1)                    | LSTM-Base  | qlike     |    1.7372 |      0.0897 |          2.04   |            0.0477 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | ARIMA-GARCH                   | LSTM-Base  | qlike     |    1.7653 |      0.0848 |          2.1023 |            0.0416 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | EGARCH(1,1)                   | LSTM-Base  | qlike     |    1.416  |      0.1641 |          1.6925 |            0.098  | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | GJR-GARCH(1,1)                | LSTM-Base  | qlike     |    1.6313 |      0.1103 |          1.929  |            0.0605 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | HAR-RV                        | LSTM-Base  | qlike     |   -1.2102 |      0.233  |         -1.4522 |            0.1539 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | HAR-RV-X                      | LSTM-Base  | qlike     |   -1.2205 |      0.2291 |         -1.4422 |            0.1567 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | LSTM-Base                     | No-Change  | mse       |    0.5365 |      0.5944 |          0.514  |            0.61   | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | LSTM-GPR                      | No-Change  | mse       |    2.4162 |      0.0201 |          1.9866 |            0.0535 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | LSTM-Sentiment                | No-Change  | mse       |    0.3332 |      0.7407 |          0.2915 |            0.7721 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | LSTM-Sentiment-US-only        | No-Change  | mse       |    0.5271 |      0.6009 |          0.5029 |            0.6176 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | LSTM-Sentiment-UK-only        | No-Change  | mse       |    0.5271 |      0.6009 |          0.5029 |            0.6176 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | GPR-LSTM                      | No-Change  | mse       |    1.0848 |      0.2842 |          0.9827 |            0.3314 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | GPR-LSTM-Extended             | No-Change  | mse       |    1.3348 |      0.1891 |          0.9878 |            0.3289 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | LSTM-Sentiment-MatchedControl | No-Change  | mse       |    0.3417 |      0.7343 |          0.2993 |            0.7662 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | Transformer                   | No-Change  | mse       |    1.8313 |      0.0742 |          1.3945 |            0.1705 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | XGBoost                       | No-Change  | mse       |    6.1273 |      0      |          7.2684 |            0      | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | ARIMA                         | No-Change  | mse       |   -1.2864 |      0.2054 |         -1.1106 |            0.273  | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | ARIMAX                        | No-Change  | mse       |    0.0752 |      0.9404 |          0.0442 |            0.9649 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | GARCH(1,1)                    | No-Change  | mse       |    1.1362 |      0.2623 |          1.293  |            0.2031 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | ARIMA-GARCH                   | No-Change  | mse       |    1.0558 |      0.2971 |          1.0786 |            0.2869 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | EGARCH(1,1)                   | No-Change  | mse       |    1.0017 |      0.3222 |          1.0759 |            0.2881 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | GJR-GARCH(1,1)                | No-Change  | mse       |    1.0337 |      0.3072 |          1.0373 |            0.3056 | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | HAR-RV                        | No-Change  | mse       |   -1.1216 |      0.2684 |         -0.8287 |            0.412  | Newey-West HAC (maxlags=1) |  nan      |    nan      |
| oil         | volatility | HAR-RV-X                      | No-Change  | mse       |   -0.7954 |      0.4309 |         -0.6328 |            0.5303 | Newey-West HAC (maxlags=1) |  nan      |    nan      |

## 4. Geopolitical Event Study [-2, +2 Months]
| event                   | anchor_date   | category               |   gold_cum_ret_pct_event_to_post |   oil_cum_ret_pct_event_to_post |   gpr_at_anchor |   gpr_peak_in_window |   us_sent_mean_window |   uk_sent_mean_window |
|:------------------------|:--------------|:-----------------------|---------------------------------:|--------------------------------:|----------------:|---------------------:|----------------------:|----------------------:|
| Arab_Spring_Libya       | 2011-02-01    | geopolitical_conflict  |                           0.3859 |                         23.9125 |          90.014 |              136.888 |                   nan |                   nan |
| Iran_Sanctions_2012     | 2012-01-01    | geopolitical_sanctions |                          -0.8217 |                          6.5766 |          79.635 |               92.446 |                   nan |                   nan |
| US_JCPOA_Exit           | 2018-05-01    | geopolitical_sanctions |                          -7.9285 |                          5.3653 |         125.667 |              125.667 |                   nan |                   nan |
| Russia_Ukraine_Invasion | 2022-02-01    | geopolitical_conflict  |                           6.4403 |                         25.1881 |         216.159 |              318.955 |                   nan |                   nan |
| Middle_East_Red_Sea     | 2023-10-01    | geopolitical_conflict  |                           6.5447 |                        -21.4061 |         197.887 |              197.887 |                   nan |                   nan |
| Hormuz_Conflict_2026    | 2026-03-01    | geopolitical_conflict  |                           0.16   |                         51.8611 |         330.177 |              330.177 |                   nan |                   nan |
