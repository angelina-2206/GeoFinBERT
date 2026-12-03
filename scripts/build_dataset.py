"""CLI entrypoint to construct unified monthly (US/UK + 11 BRICS+) and daily research datasets."""

from geofinbert.data.unified_builder import (
    build_unified_monthly_datasets,
    build_unified_daily_dataset,
)


def main():
    print("=" * 72)
    print("PHASE 5 & 6: BUILDING UNIFIED GEOPOLITICAL & COMMODITY DATASETS")
    print("=" * 72)
    build_unified_monthly_datasets()
    build_unified_daily_dataset()
    print("\nUnified research datasets built successfully.")


if __name__ == "__main__":
    main()
