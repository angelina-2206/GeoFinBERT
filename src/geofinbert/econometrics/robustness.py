"""
Econometric Robustness Suite (Sub-samples, Winsorization, GPR vs GPRT vs GPRA).
"""

from typing import List
import numpy as np
import pandas as pd

from geofinbert.econometrics.regression import fit_hac_ols


def winsorize_series(s: pd.Series, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.Series:
    """Winsorize series at lower and upper empirical quantiles."""
    lo = s.quantile(lower_q)
    hi = s.quantile(upper_q)
    return s.clip(lower=lo, upper=hi)


def run_econometric_robustness_checks(
    global_df: pd.DataFrame,
    y_col: str = "oil_ret_pct",
    x_cols: List[str] = None,
    hac_lags: int = 3,
) -> pd.DataFrame:
    """
    Run sensitivity checks comparing Full Sample vs Pre-2020 vs 2020-2026 subsamples
    and 1%/99% Winsorized series.
    """
    feats = x_cols or [c for c in ("gpr_global", "vix", "dxy_ret_pct", "epu_us", "us_sent_mean", "uk_sent_mean") if c in global_df.columns]
    df = global_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    w_df = df.copy()
    for c in [y_col] + feats:
        if c in w_df.columns:
            w_df[c] = winsorize_series(pd.to_numeric(w_df[c], errors="coerce"))

    checks = [
        ("Full_Sample", df),
        ("Pre2020_Subsample", df[df["date"] < "2020-01-01"]),
        ("Post2020_Subsample", df[df["date"] >= "2020-01-01"]),
        ("Winsorized_1_99", w_df),
    ]
    tables = []
    for label, sub in checks:
        t = fit_hac_ols(sub, y_col, feats, spec_name=f"Robust_{y_col}_{label}", country="Global", hac_lags=hac_lags)
        if not t.empty:
            tables.append(t)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
