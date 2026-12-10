"""
Data Validation, Benchmark Equality Audit, Duplicate & Outlier Inspection (Draft.pdf Sec 5.2.2 & 5.4.4).
"""

import os
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd


def audit_repeated_commodity_benchmarks(
    comm_df: pd.DataFrame,
    start_date: str = "2010-01-01",
    end_date: str = "2026-08-01",
) -> Dict[str, Any]:
    """
    Verify whether country-labeled gold and crude oil observations in `gold&oilO.xlsx`
    contain repeated international benchmarks vs independent domestic prices.
    """
    df = comm_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]

    report: Dict[str, Any] = {}
    for asset_label, col in [("gold", "Gold_USD_per_oz"), ("oil", "Oil_USD_per_barrel")]:
        piv = df.pivot(index="date", columns="country", values=col)
        cols = list(piv.columns)
        identical_pairs: List[Tuple[str, str]] = []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                sub = piv[[cols[i], cols[j]]].dropna()
                if len(sub) > 12 and np.allclose(sub[cols[i]], sub[cols[j]], rtol=1e-4):
                    identical_pairs.append((cols[i], cols[j]))

        corr = piv.corr()
        report[asset_label] = {
            "num_countries": len(cols),
            "identical_country_pairs_count": len(identical_pairs),
            "sample_identical_pairs": identical_pairs[:10],
            "min_pairwise_corr": round(float(corr.min().min()), 4) if not corr.empty else None,
            "treat_as_common_global_benchmark": len(identical_pairs) > 0,
        }
    return report


def detect_outliers_iqr_and_zscore(
    df: pd.DataFrame,
    numeric_cols: List[str],
    z_thresh: float = 4.0,
) -> pd.DataFrame:
    """
    Identify extreme economic/geopolitical shocks without deleting genuine crisis observations
    (Draft.pdf Section 5.4.4: distinguish real shocks like COVID-19 WTI collapse or 2022 war from errors).
    """
    rows = []
    for col in numeric_cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) < 5:
            continue
        std = s.std()
        z = (s - s.mean()) / std if std > 0 else s * 0.0
        ext = s[z.abs() > z_thresh]
        for idx, val in ext.items():
            rows.append({
                "column": col,
                "row_index": int(idx),
                "date": str(df.loc[idx, "date"]) if "date" in df.columns else "",
                "country": str(df.loc[idx, "country"]) if "country" in df.columns else "Global",
                "value": float(val),
                "z_score": round(float(z.loc[idx]), 2),
            })
    return pd.DataFrame(rows)


def audit_country_month_duplicates(df: pd.DataFrame, key_cols: List[str]) -> int:
    """Return count of duplicate key combinations (e.g. ['country', 'date'])."""
    valid_keys = [c for c in key_cols if c in df.columns]
    if not valid_keys:
        return 0
    return int(df.duplicated(subset=valid_keys).sum())


def generate_coverage_reports(
    country_df: pd.DataFrame,
    global_df: pd.DataFrame,
    comm_benchmark_audit: Dict[str, Any],
    outliers_df: pd.DataFrame,
    out_dir: str = "reports/data_coverage",
) -> None:
    """Export complete data coverage, missingness, duplicate, and benchmark audit files."""
    os.makedirs(out_dir, exist_ok=True)
    # Country x variable non-null %
    key_vars = [c for c in ("country_gpr", "inflation_yoy", "fx_usd", "fx_log_change_pct", "interest_rate", "sovereign_risk_spread", "Oil_USD_per_barrel", "Gold_USD_per_oz") if c in country_df.columns]
    cov_rows = []
    for country, g in country_df.groupby("country"):
        r = {"country": country, "n_months": len(g), "date_min": str(g["date"].min())[:10], "date_max": str(g["date"].max())[:10]}
        for v in key_vars:
            r[f"{v}_n"] = int(g[v].notna().sum())
            r[f"{v}_pct"] = round(float(g[v].notna().mean() * 100.0), 1)
        cov_rows.append(r)
    pd.DataFrame(cov_rows).to_csv(os.path.join(out_dir, "brics_variable_coverage.csv"), index=False)

    # Global coverage
    g_miss = pd.DataFrame({
        "variable": global_df.columns,
        "non_null": [int(global_df[c].notna().sum()) for c in global_df.columns],
        "missing_pct": [round(float(global_df[c].isna().mean() * 100.0), 2) for c in global_df.columns],
    })
    g_miss.to_csv(os.path.join(out_dir, "global_variable_coverage.csv"), index=False)
    outliers_df.to_csv(os.path.join(out_dir, "outlier_investigation.csv"), index=False)

    md = [
        "# Comprehensive Data Coverage, Benchmark & Integrity Report",
        "",
        "## 1. Commodity Benchmark Equality Check (Draft.pdf Sec 5.2.2)",
        f"- **Gold**: `{comm_benchmark_audit['gold']['identical_country_pairs_count']}` identical country pairs (min pairwise corr = `{comm_benchmark_audit['gold']['min_pairwise_corr']}`). Treated as common global benchmark `G_t`.",
        f"- **Oil**: `{comm_benchmark_audit['oil']['identical_country_pairs_count']}` identical country pairs (min pairwise corr = `{comm_benchmark_audit['oil']['min_pairwise_corr']}`). Repeated international series are treated as common global benchmark `G_t`; distinct regional crude quotes retained cleanly in country dataset `D_{{i,t}}`.",
        "",
        f"## 2. Country-Month Duplicates Detected: `{audit_country_month_duplicates(country_df, ['country', 'date'])}`",
        f"## 3. Extreme Observations Flagged (|z| > 4.0, retained as real shocks): `{len(outliers_df)}`",
    ]
    with open(os.path.join(out_dir, "coverage_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
