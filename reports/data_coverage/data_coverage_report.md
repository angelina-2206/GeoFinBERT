# Phase 2: 11 BRICS+ & US/UK Data Coverage Report

**Generated**: 2026-12-03  
**Target Window**: `2010-01-01` to `2026-08-01` (200 Monthly Observations per Country)

## 1. Country-Level Variable Coverage (% Non-Null across 200 Months)
| Country | Layer | Gold | Oil | Country GPR | Inflation YoY | FX (vs USD) | Interest Rate | Sovereign Risk Proxy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **United States** | Layer A (Primary) | 100.0% | 98.5% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| **United Kingdom** | Layer A (Primary) | 100.0% | 98.5% | 100.0% | 91.5% | 100.0% | 100.0% | 100.0% |
| **Brazil** | Layer B (BRICS+) | 100.0% | 100.0% | 100.0% | 91.5% | 100.0% | 100.0% | 0.0% |
| **Russia** | Layer B (BRICS+) | 100.0% | 100.0% | 100.0% | 73.5% | 100.0% | 100.0% | 51.0% |
| **India** | Layer B (BRICS+) | 100.0% | 98.5% | 100.0% | 91.0% | 100.0% | 100.0% | 88.5% |
| **China** | Layer B (BRICS+) | 100.0% | 98.5% | 100.0% | 90.5% | 100.0% | 100.0% | 0.0% |
| **South Africa** | Layer B (BRICS+) | 100.0% | 100.0% | 100.0% | 90.5% | 100.0% | 100.0% | 100.0% |
| **Egypt** | Layer B (BRICS+) | 100.0% | 100.0% | 100.0% | 82.5% | 100.0% | 100.0% | 0.0% |
| **Ethiopia** | Layer B (BRICS+) | 100.0% | 100.0% | 100.0% | 74.0% | 100.0% | 100.0% | 0.0% |
| **Iran** | Layer B (BRICS+) | 100.0% | 100.0% | 100.0% | 91.5% | 83.5% | 100.0% | 0.0% |
| **Saudi Arabia** | Layer B (BRICS+) | 100.0% | 98.5% | 100.0% | 91.5% | 100.0% | 100.0% | 0.0% |
| **UAE** | Layer B (BRICS+) | 100.0% | 100.0% | 100.0% | 90.0% | 100.0% | 100.0% | 0.0% |
| **Indonesia** | Layer B (BRICS+) | 100.0% | 100.0% | 100.0% | 91.5% | 100.0% | 100.0% | 0.0% |

## 2. External Global & Macro Source Collection Status
| Variable | Source ID | Status | Observations | Date Range |
| :--- | :--- | :--- | :---: | :--- |
| `gold_and_oil_prices_returns` | `primarayVardatan1/gold_and_oil_log_returns.xlsx` | validated | 2603 | 2010-01-01 -> 2026-11-01 |
| `gpr_brics_and_ta` | `primarayVardatan1/gpr_index.xlsx` | validated | 2222 | 2010-01-01 -> 2026-10-01 |
| `brics_fx_usd` | `macro_economicdata/BRICS_USD_Master_Flat.csv` | validated | 2167 | 2010-01-01 -> 2026-08-01 |
| `brics_interest_rates` | `macro_economicdata/BRICS_Interest_Rates_Grids_Jan2010_Aug2026.xlsx` | validated | 2200 | 2010-01-01 -> 2026-08-01 |
| `brics_inflation_yoy` | `macro_economicdata/infaltionrealnf.xlsx` | validated_with_gaps | 1916 | 2010-01-01 -> 2025-03-01 |
| `global_epu_dxy_emv` | `macro_economicdata/{dxy,Global_Policy_Uncertainty_Data,e_vix}` | validated | 200 | 2010-01-01 -> 2026-08-01 |
| `us_cpi_index` | `FRED:CPIAUCSL` | downloaded | 213 | 2009-01-01 -> 2026-10-01 |
| `dxy_broad_fred` | `FRED:DTWEXBGS` | downloaded | 4447 | 2009-01-01 -> 2026-11-11 |
| `vix_cboe` | `FRED:VIXCLS` | downloaded | 4526 | 2009-01-01 -> 2026-11-11 |
| `us_interest_rate` | `FRED:FEDFUNDS` | downloaded | 215 | 2009-01-01 -> 2026-11-01 |
| `brent_oil_daily` | `FRED:DCOILBRENTEU` | downloaded | 4518 | 2009-01-01 -> 2026-11-11 |
| `wti_oil_daily` | `FRED:DCOILWTICO` | downloaded | 4426 | 2009-01-01 -> 2026-11-11 |
| `us_epu` | `FRED:USEPUINDXM` | downloaded | 215 | 2009-01-01 -> 2026-11-01 |
| `uk_interest_rate` | `FRED:IRSTCI01GBM156N` | downloaded | 214 | 2009-01-01 -> 2026-10-01 |
| `us_10y_yield` | `FRED:GS10` | downloaded | 215 | 2009-01-01 -> 2026-11-01 |
| `uk_fx_usd_per_gbp` | `FRED:EXUSUK` | downloaded | 215 | 2009-01-01 -> 2026-11-01 |
| `uk_epu` | `FRED:UKEPUINDXM` | downloaded | 215 | 2009-01-01 -> 2026-11-01 |
| `uk_inflation_yoy` | `FRED:CPALTT01GBM659N` | downloaded | 195 | 2009-01-01 -> 2025-03-01 |
| `uk_10y_yield` | `FRED:IRLTLT01GBM156N` | downloaded | 214 | 2009-01-01 -> 2026-10-01 |
| `us_baa_10y_spread` | `FRED:BAA10YM` | downloaded | 215 | 2009-01-01 -> 2026-11-01 |
| `us_hy_credit_oas` | `FRED:BAMLH0A0HYM2` | downloaded | 771 | 2023-12-04 -> 2026-11-11 |
| `em_sovereign_corp_oas` | `FRED:BAMLEMCBPIOAS` | downloaded | 771 | 2023-12-04 -> 2026-11-11 |
| `ind_10y_yield` | `FRED:INDIRLTLT01STM` | downloaded | 179 | 2011-12-01 -> 2026-10-01 |
| `chn_10y_yield` | `FRED:IRLTLT01CNM156N` | unavailable | 0 | None -> None |
| `rus_10y_yield` | `FRED:IRLTLT01RUM156N` | downloaded | 114 | 2009-01-01 -> 2018-06-01 |
| `zaf_10y_yield` | `FRED:IRLTLT01ZAM156N` | downloaded | 214 | 2009-01-01 -> 2026-10-01 |
| `bra_10y_yield` | `FRED:IRLTLT01BRM156N` | unavailable | 0 | None -> None |
| `gpr_us_uk_global` | `Caldara_Iacoviello_GPR` | downloaded | 1523 | 1900-01-01 -> 2026-11-01 |
| `gold_daily_close` | `Yahoo:GC=F` | downloaded | 4492 | 2009-01-02 -> 2026-11-10 |
| `wti_daily_close` | `Yahoo:CL=F` | downloaded | 4492 | 2009-01-02 -> 2026-11-10 |
| `brent_daily_close` | `Yahoo:BZ=F` | downloaded | 4443 | 2009-01-02 -> 2026-11-10 |