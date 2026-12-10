"""CLI Integrated Dataset Builder producing Country D_{i,t} & Global G_t Datasets (Draft.pdf Sec 5.6.1)."""

from geofinbert.data.dataset_builder import build_draft_compliant_datasets


def main():
    c_df, g_df = build_draft_compliant_datasets()
    print(f"[Integrated Dataset] Country D_{{i,t}}: {c_df.shape} | Global G_t: {g_df.shape}")


if __name__ == "__main__":
    main()
