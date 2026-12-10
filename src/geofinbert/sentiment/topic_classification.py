"""Topic Classification taxonomy for financial and geopolitical news (Draft.pdf Sec 5.5.1 & Part 7)."""

import re
import pandas as pd


TOPIC_PATTERNS = {
    "us_iran_relations": re.compile(r"\b(iran|tehran|irgc|hormuz|jcpoa|iranian)\b", re.I),
    "war_and_conflict": re.compile(r"\b(war|missile|airstrike|invasion|troops|combat|military|houthi|red sea|gaza|israel|ukraine)\b", re.I),
    "sanctions_and_trade": re.compile(r"\b(sanction|embargo|tariff|export ban|ofac|trade war|restriction)\b", re.I),
    "oil_crude_markets": re.compile(r"\b(crude|oil|brent|wti|opec|barrel|petroleum|refinery|pipeline|spr)\b", re.I),
    "gold_bullion_markets": re.compile(r"\b(gold|bullion|xau|precious metal|silver|safe haven|lbma)\b", re.I),
    "monetary_policy": re.compile(r"\b(federal reserve|fomc|rate hike|rate cut|bank of england|central bank|inflation|cpi|yield)\b", re.I),
}


def classify_article_topic_granular(text: str) -> str:
    """Assign granular research topic taxonomy supporting topic-level sentiment comparisons."""
    t = str(text or "")
    for topic_name, pat in TOPIC_PATTERNS.items():
        if pat.search(t):
            return topic_name
    return "general_macro_finance"


def add_granular_topics(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    out = df.copy()
    out["granular_topic"] = out[text_col].astype(str).apply(classify_article_topic_granular)
    return out
