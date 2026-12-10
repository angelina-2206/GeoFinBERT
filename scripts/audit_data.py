"""CLI Phase 1 & Data Integrity Audit Script."""

from geofinbert.data.archive_loader import load_commodity_prices_and_returns
from geofinbert.data.validation import audit_repeated_commodity_benchmarks
from geofinbert.data.dataset_builder import build_draft_compliant_datasets


def main():
    print("=" * 72)
    print("GEOFINBERT + GPR-LSTM: DATA AUDIT & BENCHMARK INTEGRITY CHECK")
    print("=" * 72)
    comm = load_commodity_prices_and_returns("data/raw/primarayVardatan1")
    audit = audit_repeated_commodity_benchmarks(comm)
    print("Commodity Benchmark Equality Audit:", audit)
    c_df, g_df = build_draft_compliant_datasets()
    print(f"Country panel D_{{i,t}}: {c_df.shape} | Global commodity G_t: {g_df.shape}")


if __name__ == "__main__":
    main()
