"""Tests for country identifiers, duplicate checks, missing values, and benchmark equality."""

import numpy as np
import pandas as pd
from geofinbert.data.archive_loader import COUNTRY_CANONICAL_MAP, BRICS_PLUS_COUNTRIES
from geofinbert.data.validation import audit_country_month_duplicates, audit_repeated_commodity_benchmarks


def test_brics_country_canonicalization():
    assert len(BRICS_PLUS_COUNTRIES) == 11
    assert COUNTRY_CANONICAL_MAP["Egypt, Arab Rep."] == "Egypt"
    assert COUNTRY_CANONICAL_MAP["Iran, Islamic Rep."] == "Iran"
    assert COUNTRY_CANONICAL_MAP["ARE"] == "UAE"


def test_duplicate_and_benchmark_checks():
    df = pd.DataFrame({
        "date": ["2020-01-01", "2020-02-01", "2020-01-01", "2020-02-01"],
        "country": ["India", "India", "China", "China"],
        "Gold_USD_per_oz": [1500.0, 1550.0, 1500.0, 1550.0],
        "Oil_USD_per_barrel": [60.0, 55.0, 60.0, 55.0],
    })
    assert audit_country_month_duplicates(df, ["country", "date"]) == 0
    audit = audit_repeated_commodity_benchmarks(df, "2020-01-01", "2020-12-01")
    assert audit["gold"]["identical_country_pairs_count"] == 0  # < 12 obs guard
