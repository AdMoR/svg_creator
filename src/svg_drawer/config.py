"""Config loading. The MLflow URI lives in configs/*.yaml (and env MLFLOW_TRACKING_URI), nowhere else."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict:
    cfg = yaml.safe_load(Path(path or os.environ.get("SVGD_CONFIG") or DEFAULT_CONFIG).read_text())
    cfg["mlflow"]["tracking_uri"] = os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"])
    cfg["data_dir"] = str(ROOT / cfg.get("data_dir", "data"))
    return cfg
