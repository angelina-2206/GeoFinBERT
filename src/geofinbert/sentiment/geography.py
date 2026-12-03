"""
Geographic provenance & content tagging for GeoFinBERT news articles.
Distinguishes:
  - Country of publication (`pub_country`)
  - Country discussed (`discussed_country`)
  - Geopolitical event region (`event_region`)
  - Commodity / market relevance (`commodity_focus`)
  - Separate analytical indicators for US, UK, and 11 BRICS+ streams.
"""

import re
from typing import Dict, List
import pandas as pd


US_PUBLISHERS = {
    "marketwatch", "cnbc", "benzinga", "zerohedge", "globenewswire",
    "investing_us", "thestreet", "fortune", "yahoo", "finance_yahoo",
    "oilprice", "seekingalpha", "bloomberg_us", "wsj", "nj", "barrons",
}

UK_PUBLISHERS = {
    "ft", "financialtimes", "bbc", "guardian", "telegraph", "cityam",
    "skynews", "reuters_uk", "investing_uk", "proactiveinvestors_uk",
}

INDIA_PUBLISHERS = {"economictimes", "moneycontrol", "livemint", "business_standard"}

US_PATTERNS = re.compile(
    r"\b(united states|u\.s\.|u\.s|usa|washington|federal reserve|fomc|powell|yellen|treasury|"
    r"white house|pentagon|wall street|cushing|eia|wti|nymex|dollar|greenback|nasdaq|s&p 500|dow jones)\b",
    re.IGNORECASE,
)

UK_PATTERNS = re.compile(
    r"\b(united kingdom|u\.k\.|britain|british|england|london|bank of england|boe|"
    r"ftse|sterling|pound|gbp|downing street|westminster|north sea|brent|lbma|chancellor)\b",
    re.IGNORECASE,
)

COUNTRY_KEYWORDS: Dict[str, re.Pattern] = {
    "United States": US_PATTERNS,
    "United Kingdom": UK_PATTERNS,
    "Iran": re.compile(r"\b(iran|iranian|tehran|irgc|jcpoa|khamenei|hormuz)\b", re.IGNORECASE),
    "Russia": re.compile(r"\b(russia|russian|moscow|kremlin|putin|urals|gazprom|rosneft)\b", re.IGNORECASE),
    "China": re.compile(r"\b(china|chinese|beijing|pboc|shanghai|yuan|renminbi)\b", re.IGNORECASE),
    "India": re.compile(r"\b(india|indian|new delhi|mumbai|rbi|rupee|mcx|sensex|nifty)\b", re.IGNORECASE),
    "Saudi Arabia": re.compile(r"\b(saudi|riyadh|aramco|opec|mohammed bin salman)\b", re.IGNORECASE),
    "UAE": re.compile(r"\b(uae|emirates|dubai|abu dhabi|adnoc)\b", re.IGNORECASE),
    "Brazil": re.compile(r"\b(brazil|brazilian|brasilia|petrobras|selic|real)\b", re.IGNORECASE),
    "South Africa": re.compile(r"\b(south africa|johannesburg|pretoria|rand|sarb)\b", re.IGNORECASE),
    "Egypt": re.compile(r"\b(egypt|egyptian|cairo|suez canal)\b", re.IGNORECASE),
    "Indonesia": re.compile(r"\b(indonesia|indonesian|jakarta|pertamina|rupiah)\b", re.IGNORECASE),
    "Ethiopia": re.compile(r"\b(ethiopia|ethiopian|addis ababa|birr)\b", re.IGNORECASE),
}

BRICS_SET = {
    "Brazil", "Russia", "India", "China", "South Africa",
    "Egypt", "Ethiopia", "Iran", "Saudi Arabia", "UAE", "Indonesia",
}


def infer_pub_country(source: str, url: str = "") -> str:
    """Infer publication country strictly from publisher name or TLD without assuming topic country."""
    s = str(source or "").lower().strip()
    u = str(url or "").lower().strip()
    if ".co.uk" in u or ".gov.uk" in u or s in UK_PUBLISHERS:
        return "United Kingdom"
    if s in US_PUBLISHERS or "marketwatch.com" in u or "cnbc.com" in u or "oilprice.com" in u:
        return "United States"
    if s in INDIA_PUBLISHERS or "economictimes.indiatimes.com" in u or "moneycontrol.com" in u:
        return "India"
    return "International"


def classify_article_geography(text: str, source: str = "", url: str = "") -> Dict[str, object]:
    """
    Identify geographic dimensions and commodity relevance for a single article.
    Never equates publication country automatically with discussed country unless
    domestic context is absent; tracks separate US, UK, and BRICS+ relevance flags.
    """
    t = str(text or "")
    pub_country = infer_pub_country(source, url)

    match_counts: Dict[str, int] = {}
    for country, pat in COUNTRY_KEYWORDS.items():
        cnt = len(pat.findall(t))
        if cnt > 0:
            match_counts[country] = cnt

    if match_counts:
        discussed_country = max(match_counts.items(), key=lambda kv: kv[1])[0]
    else:
        discussed_country = "Global"

    is_us = ("United States" in match_counts) or (pub_country == "United States" and "fed" in t.lower())
    is_uk = ("United Kingdom" in match_counts) or (pub_country == "United Kingdom")
    is_brics = any(c in BRICS_SET for c in match_counts)

    tl = t.lower()
    if any(k in tl for k in ("iran", "tehran", "irgc", "jcpoa", "hormuz")):
        event_region = "US_Iran"
    elif any(k in tl for k in ("ukraine", "kyiv", "russia", "moscow", "kremlin")):
        event_region = "Russia_Ukraine"
    elif any(k in tl for k in ("middle east", "red sea", "houthi", "gaza", "israel", "lebanon", "saudi", "persian gulf")):
        event_region = "Middle_East"
    elif is_uk:
        event_region = "UK_Europe"
    elif is_us:
        event_region = "US_Market"
    elif is_brics:
        event_region = "BRICS_International"
    else:
        event_region = "Global"

    has_oil = any(k in tl for k in ("crude", "oil", "brent", "wti", "opec", "petroleum", "barrel", "refinery"))
    has_gold = any(k in tl for k in ("gold", "bullion", "xau", "precious metal", "lbma"))
    if has_oil and has_gold:
        commodity_focus = "both"
    elif has_oil:
        commodity_focus = "oil"
    elif has_gold:
        commodity_focus = "gold"
    else:
        commodity_focus = "macro"

    return {
        "pub_country": pub_country,
        "discussed_country": discussed_country,
        "event_region": event_region,
        "commodity_focus": commodity_focus,
        "is_us_relevant": bool(is_us),
        "is_uk_relevant": bool(is_uk),
        "is_brics_relevant": bool(is_brics),
    }


def tag_corpus_geography(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Vectorized/row-wise geographic tagging over an article DataFrame."""
    out = df.copy()
    records: List[Dict[str, object]] = []
    sources = out["source"].tolist() if "source" in out.columns else [""] * len(out)
    urls = out["url"].tolist() if "url" in out.columns else [""] * len(out)
    for text, src, u in zip(out[text_col].astype(str).tolist(), sources, urls):
        records.append(classify_article_geography(text, src, u))
    geo_df = pd.DataFrame(records, index=out.index)
    for col in geo_df.columns:
        out[col] = geo_df[col]
    return out
