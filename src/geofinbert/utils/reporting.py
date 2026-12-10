"""Automated academic table and figure export helpers (CSV, XLSX, Markdown)."""

from pathlib import Path
from typing import Dict
import pandas as pd


def export_table(df: pd.DataFrame, base_path: str, sheet_name: str = "Results") -> Dict[str, str]:
    """Export a DataFrame to CSV, Excel (.xlsx), and Markdown (.md) consistently."""
    p = Path(base_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    csv_p = str(p.with_suffix(".csv"))
    xlsx_p = str(p.with_suffix(".xlsx"))
    md_p = str(p.with_suffix(".md"))

    df.to_csv(csv_p, index=False, encoding="utf-8")
    try:
        df.to_excel(xlsx_p, sheet_name=sheet_name[:31], index=False, engine="openpyxl")
    except Exception:
        pass
    try:
        with open(md_p, "w", encoding="utf-8") as f:
            f.write(df.to_markdown(index=False))
    except Exception:
        pass
    return {"csv": csv_p, "xlsx": xlsx_p, "md": md_p}
