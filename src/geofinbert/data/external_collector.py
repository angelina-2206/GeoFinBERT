"""
Collect genuine external macroeconomic, global financial, sovereign risk,
US/UK macro, and Caldara-Iacoviello GPR data from public authoritative sources
(FRED, OECD via FRED, ICE BofA indices via FRED, and Caldara-Iacoviello archive).

Every variable records full provenance metadata: source, URL, dataset ID,
retrieval date, units, original frequency, geographical scope, and transformations.
Missing or unreachable series are logged transparently without synthetic substitution.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests


FRED_SERIES_CATALOG: Dict[str, Dict[str, str]] = {
    # Global Financial & Daily Commodities (Layer C)
    "VIXCLS": {
        "variable": "vix_cboe",
        "scope": "Global",
        "country": "Global",
        "frequency": "daily",
        "units": "Index (Points)",
        "source": "FRED / CBOE",
        "transformation": "Monthly mean and daily close preserved",
    },
    "DTWEXBGS": {
        "variable": "dxy_broad_fred",
        "scope": "Global",
        "country": "Global",
        "frequency": "daily",
        "units": "Index Jan 2006=100",
        "source": "FRED / Federal Reserve",
        "transformation": "Monthly mean and daily close",
    },
    "DCOILWTICO": {
        "variable": "wti_oil_daily",
        "scope": "Global",
        "country": "Global",
        "frequency": "daily",
        "units": "USD per barrel",
        "source": "FRED / EIA",
        "transformation": "Log returns and rolling realized volatility",
    },
    "DCOILBRENTEU": {
        "variable": "brent_oil_daily",
        "scope": "Global",
        "country": "Global",
        "frequency": "daily",
        "units": "USD per barrel",
        "source": "FRED / EIA",
        "transformation": "Log returns and rolling realized volatility",
    },
    # Layer A: United States Macro, EPU, Sovereign Benchmark
    "CPIAUCSL": {
        "variable": "us_cpi_index",
        "scope": "Primary_US",
        "country": "United States",
        "frequency": "monthly",
        "units": "Index 1982-1984=100",
        "source": "FRED / BLS",
        "transformation": "12-month YoY % inflation computed causally",
    },
    "FEDFUNDS": {
        "variable": "us_interest_rate",
        "scope": "Primary_US",
        "country": "United States",
        "frequency": "monthly",
        "units": "Percent per annum",
        "source": "FRED / Federal Reserve",
        "transformation": "Level (monthly)",
    },
    "USEPUINDXM": {
        "variable": "us_epu",
        "scope": "Primary_US",
        "country": "United States",
        "frequency": "monthly",
        "units": "Index",
        "source": "FRED / Baker-Bloom-Davis",
        "transformation": "Level (monthly)",
    },
    "GS10": {
        "variable": "us_10y_yield",
        "scope": "Primary_US",
        "country": "United States",
        "frequency": "monthly",
        "units": "Percent per annum",
        "source": "FRED / US Treasury",
        "transformation": "Risk-free benchmark for sovereign spreads",
    },
    # Layer A: United Kingdom Macro, FX, EPU, 10Y Gilt
    "CPALTT01GBM659N": {
        "variable": "uk_inflation_yoy",
        "scope": "Primary_UK",
        "country": "United Kingdom",
        "frequency": "monthly",
        "units": "YoY Percent Growth",
        "source": "FRED / OECD",
        "transformation": "Level YoY %",
    },
    "IRSTCI01GBM156N": {
        "variable": "uk_interest_rate",
        "scope": "Primary_UK",
        "country": "United Kingdom",
        "frequency": "monthly",
        "units": "Percent per annum",
        "source": "FRED / OECD",
        "transformation": "Level (monthly)",
    },
    "EXUSUK": {
        "variable": "uk_fx_usd_per_gbp",
        "scope": "Primary_UK",
        "country": "United Kingdom",
        "frequency": "monthly",
        "units": "USD per 1 GBP",
        "source": "FRED / Federal Reserve",
        "transformation": "Inverse gives GBP per 1 USD",
    },
    "UKEPUINDXM": {
        "variable": "uk_epu",
        "scope": "Primary_UK",
        "country": "United Kingdom",
        "frequency": "monthly",
        "units": "Index",
        "source": "FRED / Baker-Bloom-Davis",
        "transformation": "Level (monthly)",
    },
    "IRLTLT01GBM156N": {
        "variable": "uk_10y_yield",
        "scope": "Primary_UK",
        "country": "United Kingdom",
        "frequency": "monthly",
        "units": "Percent per annum",
        "source": "FRED / OECD",
        "transformation": "UK sovereign spread = UK 10Y - US 10Y",
    },
    # Sovereign Risk Spreads & Credit Risk Proxies (Global EM & BRICS+ 10Y Yields)
    "BAMLEMCBPIOAS": {
        "variable": "em_sovereign_corp_oas",
        "scope": "Global_EM",
        "country": "Global_EM",
        "frequency": "daily",
        "units": "Percent OAS over US Treasury",
        "source": "FRED / ICE BofA",
        "transformation": "Monthly mean and daily OAS",
    },
    "BAMLH0A0HYM2": {
        "variable": "us_hy_credit_oas",
        "scope": "Primary_US",
        "country": "United States",
        "frequency": "daily",
        "units": "Percent OAS",
        "source": "FRED / ICE BofA",
        "transformation": "US credit/sovereign risk proxy",
    },
    "BAA10YM": {
        "variable": "us_baa_10y_spread",
        "scope": "Primary_US",
        "country": "United States",
        "frequency": "monthly",
        "units": "Percent spread over US 10Y Treasury",
        "source": "FRED / Moody's",
        "transformation": "Monthly US risk spread (2010-2026)",
    },
    "IRLTLT01CNM156N": {
        "variable": "chn_10y_yield",
        "scope": "BRICS+",
        "country": "China",
        "frequency": "monthly",
        "units": "Percent per annum",
        "source": "FRED / OECD",
        "transformation": "Spread over US 10Y",
    },
    "IRLTLT01ZAM156N": {
        "variable": "zaf_10y_yield",
        "scope": "BRICS+",
        "country": "South Africa",
        "frequency": "monthly",
        "units": "Percent per annum",
        "source": "FRED / OECD",
        "transformation": "Spread over US 10Y",
    },
    "INDIRLTLT01STM": {
        "variable": "ind_10y_yield",
        "scope": "BRICS+",
        "country": "India",
        "frequency": "monthly",
        "units": "Percent per annum",
        "source": "FRED / OECD",
        "transformation": "Spread over US 10Y",
    },
    "IRLTLT01BRM156N": {
        "variable": "bra_10y_yield",
        "scope": "BRICS+",
        "country": "Brazil",
        "frequency": "monthly",
        "units": "Percent per annum",
        "source": "FRED / OECD",
        "transformation": "Spread over US 10Y",
    },
    "IRLTLT01RUM156N": {
        "variable": "rus_10y_yield",
        "scope": "BRICS+",
        "country": "Russia",
        "frequency": "monthly",
        "units": "Percent per annum",
        "source": "FRED / OECD",
        "transformation": "Spread over US 10Y",
    },
}


def _fetch_single_fred(series_id: str, cache_dir: Path, timeout: int = 12) -> Tuple[str, Optional[pd.DataFrame], str]:
    """Download a single FRED CSV series or load from cache."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    cache_path = cache_dir / f"fred_{series_id}.csv"
    try:
        resp = requests.get(url, timeout=timeout, headers={"User-Agent": "GeoFinBERT-Research/1.0"})
        if resp.status_code == 200 and "observation_date" in resp.text[:120]:
            cache_path.write_text(resp.text, encoding="utf-8")
            df = pd.read_csv(StringIO(resp.text))
            return series_id, df, "downloaded"
    except Exception as exc:
        if cache_path.exists():
            df = pd.read_csv(cache_path)
            return series_id, df, f"cached_fallback ({exc})"
        return series_id, None, f"failed ({exc})"

    if cache_path.exists():
        df = pd.read_csv(cache_path)
        return series_id, df, "cached_fallback"
    return series_id, None, "unavailable"


def fetch_fred_bundle(
    cache_dir: str = "data/raw/external",
    start_date: str = "2009-01-01",
    end_date: str = "2026-11-11",
    max_workers: int = 6,
) -> Tuple[Dict[str, pd.DataFrame], List[Dict[str, str]]]:
    """
    Concurrently fetch all documented FRED series and return parsed DataFrames +
    provenance metadata records.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    parsed: Dict[str, pd.DataFrame] = {}
    registry_rows: List[Dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_fetch_single_fred, sid, cache_path): sid
            for sid in FRED_SERIES_CATALOG
        }
        for fut in as_completed(futures):
            sid, df, status = fut.result()
            meta = FRED_SERIES_CATALOG[sid]
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
            if df is not None and len(df.columns) >= 2:
                date_col, val_col = df.columns[0], df.columns[1]
                clean = pd.DataFrame({
                    "date": pd.to_datetime(df[date_col], errors="coerce"),
                    meta["variable"]: pd.to_numeric(df[val_col], errors="coerce"),
                }).dropna(subset=["date"])
                clean = clean[(clean["date"] >= start_date) & (clean["date"] <= end_date)].sort_values("date").reset_index(drop=True)
                parsed[sid] = clean
                obs_count = int(clean[meta["variable"]].notna().sum())
                d_min = str(clean["date"].min().date()) if obs_count > 0 else "None"
                d_max = str(clean["date"].max().date()) if obs_count > 0 else "None"
            else:
                obs_count, d_min, d_max = 0, "None", "None"

            registry_rows.append({
                "variable": meta["variable"],
                "dataset_id": f"FRED:{sid}",
                "source": meta["source"],
                "url": url,
                "retrieval_date": retrieved_at,
                "units": meta["units"],
                "frequency": meta["frequency"],
                "geographical_scope": meta["scope"],
                "country": meta["country"],
                "transformation": meta["transformation"],
                "status": status,
                "valid_observations": str(obs_count),
                "date_min": d_min,
                "date_max": d_max,
            })

    return parsed, registry_rows


def fetch_iacoviello_country_gpr(
    cache_dir: str = "data/raw/external",
    timeout: int = 12,
) -> Tuple[Optional[pd.DataFrame], Dict[str, str]]:
    """
    Attempt to retrieve Caldara & Iacoviello historical GPR country export
    (`GPRC_USA`, `GPRC_GBR`, global `GPR`, `GPRT`, `GPRA`) to supplement US & UK GPR.
    Returns (df_or_none, metadata_record).
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    xls_cache = cache_path / "data_gpr_export.xls"
    url = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"
    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    status = "unavailable"
    raw_bytes = None
    try:
        resp = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code == 200 and len(resp.content) > 10000:
            raw_bytes = resp.content
            xls_cache.write_bytes(raw_bytes)
            status = "downloaded"
    except Exception as exc:
        status = f"failed ({exc})"

    if raw_bytes is None and xls_cache.exists():
        raw_bytes = xls_cache.read_bytes()
        status = "cached_fallback"

    df_out = None
    if raw_bytes is not None:
        try:
            df_raw = pd.read_excel(BytesIO(raw_bytes))
            if "month" in df_raw.columns:
                df_raw["date"] = pd.to_datetime(df_raw["month"], errors="coerce").dt.to_period("M").dt.to_timestamp()
                keep = [c for c in ["date", "GPR", "GPRT", "GPRA", "GPRC_USA", "GPRC_GBR"] if c in df_raw.columns]
                df_out = df_raw[keep].dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
        except Exception as exc:
            status = f"parse_failed ({exc})"

    meta = {
        "variable": "gpr_us_uk_global",
        "dataset_id": "Caldara_Iacoviello_GPR",
        "source": "Federal Reserve / Caldara & Iacoviello",
        "url": url,
        "retrieval_date": retrieved_at,
        "units": "Index (1985-2019=100 or country % share)",
        "frequency": "monthly",
        "geographical_scope": "Primary_US_UK_Global",
        "country": "US/UK/Global",
        "transformation": "Original series preserved",
        "status": status,
        "valid_observations": str(len(df_out)) if df_out is not None else "0",
        "date_min": str(df_out["date"].min().date()) if df_out is not None and len(df_out) else "None",
        "date_max": str(df_out["date"].max().date()) if df_out is not None and len(df_out) else "None",
    }
    return df_out, meta


def fetch_yahoo_daily_series(
    symbols: Dict[str, str],
    cache_dir: str = "data/raw/external",
    start_date: str = "2009-01-01",
    end_date: str = "2026-11-11",
    timeout: int = 12,
) -> Tuple[Dict[str, pd.DataFrame], List[Dict[str, str]]]:
    """
    Fetch genuine daily market prices from Yahoo Finance v8 chart JSON API
    (e.g., GC=F Gold futures, CL=F WTI futures, BZ=F Brent futures) with local caching.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    p1 = int(pd.Timestamp(start_date, tz="UTC").timestamp())
    p2 = int(pd.Timestamp(end_date, tz="UTC").timestamp())

    results: Dict[str, pd.DataFrame] = {}
    registry: List[Dict[str, str]] = []

    for sym, var_name in symbols.items():
        safe_sym = sym.replace("=", "_").replace("^", "_")
        cfile = cache_path / f"yahoo_{safe_sym}.csv"
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={p1}&period2={p2}&interval=1d"
        df_sym = None
        status = "unavailable"
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200:
                payload = r.json()["chart"]["result"][0]
                ts = payload.get("timestamp", [])
                adj = payload.get("indicators", {}).get("adjclose", [{}])[0].get("adjclose")
                close = payload.get("indicators", {}).get("quote", [{}])[0].get("close")
                vals = adj if adj is not None else close
                if ts and vals:
                    df_sym = pd.DataFrame({
                        "date": pd.to_datetime(ts, unit="s").normalize(),
                        var_name: pd.to_numeric(vals, errors="coerce"),
                    }).dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)
                    df_sym.to_csv(cfile, index=False)
                    status = "downloaded"
        except Exception as exc:
            status = f"failed ({exc})"

        if df_sym is None and cfile.exists():
            df_sym = pd.read_csv(cfile)
            df_sym["date"] = pd.to_datetime(df_sym["date"])
            status = "cached_fallback"

        if df_sym is not None and len(df_sym) > 0:
            results[sym] = df_sym
            n_obs = int(df_sym[var_name].notna().sum())
            d_min, d_max = str(df_sym["date"].min().date()), str(df_sym["date"].max().date())
        else:
            n_obs, d_min, d_max = 0, "None", "None"

        registry.append({
            "variable": var_name,
            "dataset_id": f"Yahoo:{sym}",
            "source": "Yahoo Finance Market Feed",
            "url": f"https://finance.yahoo.com/quote/{sym}",
            "retrieval_date": retrieved_at,
            "units": "USD / Index",
            "frequency": "daily",
            "geographical_scope": "Global",
            "country": "Global",
            "transformation": "Daily close / log returns & realized volatility",
            "status": status,
            "valid_observations": str(n_obs),
            "date_min": d_min,
            "date_max": d_max,
        })

    return results, registry

