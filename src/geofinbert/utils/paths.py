"""Path management supporting local execution and Google Colab / Drive persistence."""

import os
from pathlib import Path
from typing import Dict


def get_project_root() -> Path:
    """Return configurable project root (GEOFINBERT_PROJECT_DIR env var or CWD)."""
    env_dir = os.environ.get("GEOFINBERT_PROJECT_DIR")
    if env_dir and Path(env_dir).exists():
        return Path(env_dir)
    return Path.cwd()


def ensure_project_dirs(root: Path = None) -> Dict[str, Path]:
    """Ensure standard project subdirectories exist and return path dictionary."""
    base = root or get_project_root()
    paths = {
        "root": base,
        "configs": base / "configs",
        "data_raw": base / "data" / "raw",
        "data_interim": base / "data" / "interim",
        "data_processed": base / "data" / "processed",
        "data_external": base / "data" / "external",
        "data_sentiment": base / "data" / "sentiment",
        "data_metadata": base / "data" / "metadata",
        "models_checkpoints": base / "models" / "checkpoints",
        "models_pretrained": base / "models" / "pretrained",
        "models_outputs": base / "models" / "outputs",
        "reports": base / "reports",
        "reports_implementation": base / "reports" / "implementation",
        "reports_data_coverage": base / "reports" / "data_coverage",
        "reports_descriptive": base / "reports" / "descriptive",
        "reports_econometric": base / "reports" / "econometric",
        "reports_sentiment": base / "reports" / "sentiment",
        "reports_forecasting": base / "reports" / "forecasting",
        "reports_ablation": base / "reports" / "ablation",
        "reports_crisis": base / "reports" / "crisis",
        "reports_figures": base / "reports" / "figures",
        "reports_final": base / "reports" / "final_paper",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths
