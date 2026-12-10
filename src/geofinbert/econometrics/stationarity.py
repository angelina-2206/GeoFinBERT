"""
Stationarity & Unit-Root Diagnostic Suite (Part 6.2 & Draft.pdf Sec 4.2, 5.4.4).
Implements Augmented Dickey-Fuller (ADF), Phillips-Perron (PP), and KPSS tests
for global variables and all 11 BRICS+ country series in both levels and differences/returns.
Stationarity is reported strictly as a formal diagnostic table, never an LSTM hyperparameter.
"""

import warnings
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from arch.unitroot import PhillipsPerron


def run_single_unit_root_tests(
    series: pd.Series,
    variable: str,
    country: str,
    transformation: str = "Level",
    alpha: float = 0.05,
    regression: str = "c",
) -> Dict[str, Any]:
    """Run ADF, Phillips-Perron, and KPSS on a single clean series."""
    s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    n_obs = int(len(s))
    if n_obs < 20 or s.nunique() < 3:
        return {
            "Variable": variable,
            "Country": country,
            "Transformation": transformation,
            "ADF statistic": np.nan,
            "p-value": np.nan,
            "Critical values": "N/A",
            "Lag": np.nan,
            "Observations": n_obs,
            "PP_stat": np.nan,
            "PP_pvalue": np.nan,
            "KPSS_stat": np.nan,
            "KPSS_pvalue": np.nan,
            "Decision": "Insufficient observations",
        }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_stat, adf_p, used_lag, n_used, crit, _ = adfuller(s.values, regression=regression, autolag="AIC")
        crit_str = f"1%:{crit['1%']:.2f}, 5%:{crit['5%']:.2f}, 10%:{crit['10%']:.2f}"
        try:
            pp = PhillipsPerron(s.values, trend=regression)
            pp_stat, pp_p = float(pp.stat), float(pp.pvalue)
        except Exception:
            pp_stat, pp_p = np.nan, np.nan
        try:
            kp_stat, kp_p, _, _ = kpss(s.values, regression=regression, nlags="auto")
            kp_stat, kp_p = float(kp_stat), float(kp_p)
        except Exception:
            kp_stat, kp_p = np.nan, np.nan

    if adf_p < alpha:
        decision = "Stationary I(0) (Reject unit root)"
    else:
        decision = "Non-stationary I(1) candidate"

    return {
        "Variable": variable,
        "Country": country,
        "Transformation": transformation,
        "ADF statistic": round(float(adf_stat), 4),
        "p-value": round(float(adf_p), 4),
        "Critical values": crit_str,
        "Lag": int(used_lag),
        "Observations": int(n_used),
        "PP_stat": round(pp_stat, 4) if pd.notna(pp_stat) else np.nan,
        "PP_pvalue": round(pp_p, 4) if pd.notna(pp_p) else np.nan,
        "KPSS_stat": round(kp_stat, 4) if pd.notna(kp_stat) else np.nan,
        "KPSS_pvalue": round(kp_p, 4) if pd.notna(kp_p) else np.nan,
        "Decision": decision,
    }


def run_full_stationarity_suite(
    global_df: pd.DataFrame,
    country_df: pd.DataFrame,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Execute ADF/PP/KPSS across all required Global & Country-level series
    in Levels and Transformations (returns / first differences) without mutating inputs.
    """
    results: List[Dict[str, Any]] = []

    global_specs: List[Tuple[str, str]] = [
        ("gold_price", "Level (USD/oz)"),
        ("gold_ret_pct", "Log Return (%)"),
        ("oil_price", "Level (USD/bbl)"),
        ("oil_ret_pct", "Log Return (%)"),
        ("gold_rv_monthly", "Realized Volatility"),
        ("oil_rv_monthly", "Realized Volatility"),
        ("gpr_global", "Level"),
        ("gpr_us", "Level"),
        ("gpr_uk", "Level"),
        ("gprt", "Level"),
        ("gpra", "Level"),
        ("vix", "Level (Monthly Mean)"),
        ("dxy_broad", "Level"),
        ("dxy_ret_pct", "Log Return (%)"),
        ("epu_us", "Level"),
        ("us_sent_mean", "Monthly Score [-1,1]"),
        ("uk_sent_mean", "Monthly Score [-1,1]"),
    ]
    for col, trans in global_specs:
        if col in global_df.columns:
            results.append(run_single_unit_root_tests(global_df[col], col, "Global/Investor", trans, alpha=alpha))

    # Also test First Differences on level series that are often I(1)
    for lvl_col in ("gold_price", "oil_price", "dxy_broad"):
        if lvl_col in global_df.columns:
            diff_s = pd.to_numeric(global_df[lvl_col], errors="coerce").diff()
            results.append(run_single_unit_root_tests(diff_s, lvl_col, "Global/Investor", "First Difference", alpha=alpha))

    country_specs: List[Tuple[str, str]] = [
        ("country_gpr", "Level"),
        ("inflation_yoy", "YoY %"),
        ("fx_usd", "Level (Per USD)"),
        ("fx_log_change_pct", "Log Change (%)"),
        ("interest_rate", "Level (% p.a.)"),
        ("sovereign_risk_spread", "Spread vs US 10Y (%)"),
    ]
    for country, g in country_df.groupby("country"):
        g = g.sort_values("date")
        for col, trans in country_specs:
            if col in g.columns:
                results.append(run_single_unit_root_tests(g[col], col, str(country), trans, alpha=alpha))
                if col == "interest_rate":
                    results.append(run_single_unit_root_tests(g[col].diff(), col, str(country), "First Difference", alpha=alpha))

    return pd.DataFrame(results)
