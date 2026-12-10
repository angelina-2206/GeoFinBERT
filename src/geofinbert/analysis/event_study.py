"""Geopolitical Event Study Window Analysis ([-2, +2] Months Around Key Shocks)."""

from typing import Dict, List
import numpy as np
import pandas as pd


EVENT_ANCHORS: List[Dict[str, str]] = [
    {"event": "Arab_Spring_Libya", "anchor_date": "2011-02-01", "category": "geopolitical_conflict"},
    {"event": "Iran_Sanctions_2012", "anchor_date": "2012-01-01", "category": "geopolitical_sanctions"},
    {"event": "US_JCPOA_Exit", "anchor_date": "2018-05-01", "category": "geopolitical_sanctions"},
    {"event": "Russia_Ukraine_Invasion", "anchor_date": "2022-02-01", "category": "geopolitical_conflict"},
    {"event": "Middle_East_Red_Sea", "anchor_date": "2023-10-01", "category": "geopolitical_conflict"},
    {"event": "Hormuz_Conflict_2026", "anchor_date": "2026-03-01", "category": "geopolitical_conflict"},
]


def compute_event_study_windows(
    global_df: pd.DataFrame,
    window_pre: int = 2,
    window_post: int = 2,
) -> pd.DataFrame:
    """Compute cumulative Gold & Oil returns and GPR jump across [-window_pre, +window_post] months."""
    df = global_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    rows = []
    for ev in EVENT_ANCHORS:
        anchor = pd.Timestamp(ev["anchor_date"])
        matches = df.index[df["date"] == anchor].tolist()
        if not matches:
            continue
        idx = matches[0]
        lo = max(0, idx - window_pre)
        hi = min(len(df) - 1, idx + window_post)
        win = df.iloc[lo : hi + 1]
        post_win = df.iloc[idx : hi + 1]

        rows.append({
            "event": ev["event"],
            "anchor_date": ev["anchor_date"],
            "category": ev["category"],
            "gold_cum_ret_pct_event_to_post": round(float(post_win["gold_ret_pct"].sum()), 4) if "gold_ret_pct" in df.columns else np.nan,
            "oil_cum_ret_pct_event_to_post": round(float(post_win["oil_ret_pct"].sum()), 4) if "oil_ret_pct" in df.columns else np.nan,
            "gpr_at_anchor": round(float(df.loc[idx, "gpr_global"]), 3) if "gpr_global" in df.columns else np.nan,
            "gpr_peak_in_window": round(float(win["gpr_global"].max()), 3) if "gpr_global" in df.columns else np.nan,
            "us_sent_mean_window": round(float(post_win["us_sent_mean"].mean()), 4) if "us_sent_mean" in df.columns and post_win["us_sent_mean"].notna().any() else np.nan,
            "uk_sent_mean_window": round(float(post_win["uk_sent_mean"].mean()), 4) if "uk_sent_mean" in df.columns and post_win["uk_sent_mean"].notna().any() else np.nan,
        })
    return pd.DataFrame(rows)
