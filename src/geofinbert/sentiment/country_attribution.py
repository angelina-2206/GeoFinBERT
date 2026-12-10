"""
Country Origin vs. Country Discussed Attribution & BRICS+ Country-Targeted Sentiment (Part 7.1-7.2).
Keeps US-origin and UK-origin streams distinct and tracks BRICS+ country mentions without
fabricating values where article count is zero or insufficient.
"""

from typing import Dict, List
import numpy as np
import pandas as pd

from geofinbert.sentiment.geography import COUNTRY_KEYWORDS, infer_pub_country, classify_article_geography
from geofinbert.data.archive_loader import BRICS_PLUS_COUNTRIES


def attribute_origin_and_target_countries(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Tag pub_country, discussed_country, event_region, commodity_focus, plus per-BRICS mention flags."""
    out = df.copy()
    srcs = out["source"].tolist() if "source" in out.columns else [""] * len(out)
    urls = out["url"].tolist() if "url" in out.columns else [""] * len(out)
    texts = out[text_col].astype(str).tolist()

    geo_rows = [classify_article_geography(t, s, u) for t, s, u in zip(texts, srcs, urls)]
    geo_df = pd.DataFrame(geo_rows, index=out.index)
    for col in geo_df.columns:
        out[col] = geo_df[col]

    # Explicit boolean mention columns per BRICS+ economy
    for country in BRICS_PLUS_COUNTRIES:
        pat = COUNTRY_KEYWORDS.get(country)
        safe = country.lower().replace(" ", "_")
        out[f"mentions_{safe}"] = [bool(pat.search(t)) if pat else False for t in texts]
    return out


def build_country_targeted_sentiment_tables(
    scored_df: pd.DataFrame,
    min_monthly_articles: int = 1,
) -> Dict[str, pd.DataFrame]:
    """
    Extract US-origin vs UK-origin sentiment discussing each BRICS+ country (Part 7.2).
    Zero-article cells remain NaN (no fabrication).
    """
    df = scored_df.copy()
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp()

    summary_rows = []
    monthly_parts = []
    for country in BRICS_PLUS_COUNTRIES:
        m_col = f"mentions_{country.lower().replace(' ', '_')}"
        if m_col not in df.columns:
            continue
        sub_c = df[df[m_col] == True]
        for origin in ("United States", "United Kingdom", "All"):
            sub_o = sub_c if origin == "All" else sub_c[sub_c["pub_country"] == origin]
            n_tot = len(sub_o)
            summary_rows.append({
                "target_country": country,
                "news_origin": origin,
                "total_articles": int(n_tot),
                "mean_sentiment": round(float(sub_o["sentiment_score"].mean()), 4) if n_tot >= min_monthly_articles else np.nan,
                "neg_share": round(float((sub_o["predicted_class"] == "negative").mean()), 4) if n_tot >= min_monthly_articles else np.nan,
                "sufficient_for_regression": bool(n_tot >= 30),
            })
            if n_tot > 0:
                mg = sub_o.groupby("month", as_index=False).agg(
                    article_count=("sentiment_score", "count"),
                    mean_sentiment=("sentiment_score", "mean"),
                )
                mg["target_country"] = country
                mg["news_origin"] = origin
                monthly_parts.append(mg)

    return {
        "country_origin_summary": pd.DataFrame(summary_rows),
        "country_origin_monthly": pd.concat(monthly_parts, ignore_index=True) if monthly_parts else pd.DataFrame(),
    }
