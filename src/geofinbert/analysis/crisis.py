"""
Documented Crisis Taxonomy & Regime Comparison (Draft.pdf Section 1 & Part 11).
Explicitly distinguishes Geopolitical/Military conflicts from Financial, Monetary,
Public-Health (COVID-19), and Domestic-Liquidity disruptions rather than labeling
every market shock as geopolitical.
"""

from typing import Dict, List
import pandas as pd


DOCUMENTED_EPISODES: List[Dict[str, str]] = [
    {"name": "Eurozone_Debt_Crisis_2010_2012", "start": "2010-05-01", "end": "2012-06-30", "shock_type": "financial_sovereign"},
    {"name": "Arab_Spring_Libya_2011", "start": "2011-02-01", "end": "2011-08-31", "shock_type": "geopolitical_conflict"},
    {"name": "Iran_Sanctions_2012", "start": "2012-01-01", "end": "2012-07-31", "shock_type": "geopolitical_sanctions"},
    {"name": "US_Taper_Tantrum_2013", "start": "2013-05-01", "end": "2013-09-30", "shock_type": "monetary_policy"},
    {"name": "OPEC_Supply_Glut_2014_2016", "start": "2014-07-01", "end": "2016-02-28", "shock_type": "commodity_supply"},
    {"name": "Brexit_Vote_2016", "start": "2016-06-01", "end": "2016-08-31", "shock_type": "political_referendum"},
    {"name": "India_Demonetisation_2016", "start": "2016-11-01", "end": "2017-01-31", "shock_type": "domestic_liquidity"},
    {"name": "US_JCPOA_Withdrawal_Iran_2018_2019", "start": "2018-05-01", "end": "2019-09-30", "shock_type": "geopolitical_sanctions"},
    {"name": "COVID19_Pandemic_Shock_2020", "start": "2020-02-01", "end": "2020-06-30", "shock_type": "public_health"},
    {"name": "Russia_Ukraine_War_2022", "start": "2022-02-01", "end": "2022-11-30", "shock_type": "geopolitical_conflict"},
    {"name": "Banking_Turmoil_March_2023", "start": "2023-03-01", "end": "2023-05-31", "shock_type": "financial_banking"},
    {"name": "Middle_East_Red_Sea_2023_2024", "start": "2023-10-01", "end": "2024-06-30", "shock_type": "geopolitical_conflict"},
    {"name": "Strait_Hormuz_US_Iran_2026", "start": "2026-01-01", "end": "2026-08-31", "shock_type": "geopolitical_conflict"},
]


def classify_documented_regimes(dates: pd.Series) -> pd.DataFrame:
    """Assign episode name and strict shock typology ('Normal' vs 'geopolitical_*' vs non-geopolitical)."""
    dt = pd.to_datetime(dates)
    ep_names = pd.Series("Normal", index=dt.index, dtype=object)
    shock_types = pd.Series("normal", index=dt.index, dtype=object)
    for ep in DOCUMENTED_EPISODES:
        mask = (dt >= pd.Timestamp(ep["start"])) & (dt <= pd.Timestamp(ep["end"]))
        ep_names.loc[mask] = ep["name"]
        shock_types.loc[mask] = ep["shock_type"]
    return pd.DataFrame({
        "episode": ep_names,
        "shock_type": shock_types,
        "is_geopolitical_crisis": shock_types.str.startswith("geopolitical"),
        "is_any_crisis": shock_types != "normal",
    })


def summarize_gold_oil_across_regimes(global_df: pd.DataFrame) -> pd.DataFrame:
    """Compare mean returns, realized volatility, GPR, and US/UK sentiment across shock types."""
    df = global_df.copy()
    reg = classify_documented_regimes(df["date"])
    df = pd.concat([df, reg], axis=1)
    cols = [c for c in ("gold_ret_pct", "oil_ret_pct", "gold_rv_monthly", "oil_rv_monthly", "gpr_global", "vix", "us_sent_mean", "uk_sent_mean") if c in df.columns]
    return df.groupby("shock_type")[cols].agg(["count", "mean", "std"]).round(4)
