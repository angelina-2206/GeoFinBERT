"""Descriptive Statistics, Correlations, and Country Macro Summaries (Part 6.1)."""

from typing import Dict, List
import pandas as pd


def compute_descriptive_table(df: pd.DataFrame, cols: List[str], group_name: str = "Global") -> pd.DataFrame:
    """Compute N, Mean, Std, Min, Q25, Median, Q75, Max, Skewness, Excess Kurtosis."""
    rows = []
    for c in cols:
        if c not in df.columns:
            continue
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(s) == 0:
            continue
        rows.append({
            "group": group_name,
            "variable": c,
            "n": int(len(s)),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std(ddof=1)), 4) if len(s) > 1 else 0.0,
            "min": round(float(s.min()), 4),
            "p25": round(float(s.quantile(0.25)), 4),
            "median": round(float(s.median()), 4),
            "p75": round(float(s.quantile(0.75)), 4),
            "max": round(float(s.max()), 4),
            "skew": round(float(s.skew()), 4) if len(s) > 2 else 0.0,
            "kurtosis": round(float(s.kurtosis()), 4) if len(s) > 3 else 0.0,
        })
    return pd.DataFrame(rows)


def compute_correlation_matrices(df: pd.DataFrame, cols: List[str]) -> Dict[str, pd.DataFrame]:
    """Compute Pearson and Spearman correlation matrices across valid numeric columns."""
    valid = [c for c in cols if c in df.columns and df[c].notna().sum() >= 3]
    num = df[valid].apply(pd.to_numeric, errors="coerce")
    return {
        "pearson": num.corr(method="pearson").round(4),
        "spearman": num.corr(method="spearman").round(4),
    }


def compute_country_macro_summary(country_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize key macro and GPR variables per BRICS+ economy."""
    target_cols = [c for c in ("country_gpr", "inflation_yoy", "fx_usd", "fx_log_change_pct", "interest_rate", "sovereign_risk_spread") if c in country_df.columns]
    parts = []
    for country, g in country_df.groupby("country"):
        parts.append(compute_descriptive_table(g, target_cols, group_name=str(country)))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
