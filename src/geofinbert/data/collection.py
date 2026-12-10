"""
Data Collection Module (Part 5 / Draft.pdf Section 5.2).
Orchestrates extraction of local primary/macro archives and external FRED,
Caldara-Iacoviello, and Yahoo Finance sources, recording complete provenance metadata.
"""

from geofinbert.data.archive_loader import (
    BRICS_PLUS_COUNTRIES,
    PRIMARY_FOCUS_COUNTRIES,
    load_commodity_prices_and_returns,
    load_gpr_datasets,
    load_macro_brics_and_global,
)
from geofinbert.data.external_collector import (
    FRED_SERIES_CATALOG,
    fetch_fred_bundle,
    fetch_iacoviello_country_gpr,
    fetch_yahoo_daily_series,
)

__all__ = [
    "BRICS_PLUS_COUNTRIES",
    "PRIMARY_FOCUS_COUNTRIES",
    "load_commodity_prices_and_returns",
    "load_gpr_datasets",
    "load_macro_brics_and_global",
    "FRED_SERIES_CATALOG",
    "fetch_fred_bundle",
    "fetch_iacoviello_country_gpr",
    "fetch_yahoo_daily_series",
]
