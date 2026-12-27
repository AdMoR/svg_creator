"""MLflow access for judge experiments. Every metric, parameter and artifact of an experiment goes through Tracker.

Naming convention for logged metrics (see README.md in this folder):
    <split>/loss/<term>            raw (unweighted) value of a loss term, averaged since the last log
    <split>/loss_weighted/<term>   weight * raw value
    <split>/loss/total             sum of the weighted terms (the optimised quantity)
    <split>/<metric>               an evaluation metric
    selection/score, selection/<term>   model-selection score and its terms
    optim/lr, optim/epoch, time/seconds
with split in {train, val, test, gate_select, gate_report}.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from svg_drawer.common.config import ROOT

DEFAULT_URI = "http://127.0.0.1:5000"
FALLBACK_URI = f"sqlite:///{ROOT}/data/judge_cmp/mlflow.db"
ARTIFACTS = ROOT / "data/mlartifacts"


def _server_up(uri: str) -> bool:
    if not uri.startswith("http"): return True
    import urllib.request
    try:
        urllib.request.urlopen(uri + "/health", timeout=2); return True
    except Exception:
        return False


def flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict): out.update(flatten(v, key))
        else: out[key] = v
    return out


class Tracker:
    """Thin MLflow wrapper. enabled=False turns every call into a no-op (unit tests, dry runs)."""

    def __init__(self, experiment: str, run_name: str, enabled: bool = True):
        self.enabled = enabled; self.experiment = experiment; self.run_name = run_name; self.ml = None
        if not enabled: return
        import mlflow
        uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI)
        if not _server_up(uri):
            print(f"[tracker] MLflow server {uri} unreachable, writing to {FALLBACK_URI}", flush=True); uri = FALLBACK_URI
        mlflow.set_tracking_uri(uri)
        if not mlflow.get_experiment_by_name(experiment): mlflow.create_experiment(experiment, artifact_location=ARTIFACTS.as_uri())
        mlflow.set_experiment(experiment); self.ml = mlflow

    def start(self, params: dict, tags: dict | None = None):
        if not self.enabled: return
        self.ml.start_run(run_name=self.run_name)
        flat = {k: (str(v)[:490] if isinstance(v, (list, tuple)) else v) for k, v in flatten(params).items()}
        items = list(flat.items())
        for i in range(0, len(items), 90): self.ml.log_params(dict(items[i:i + 90]))
        if tags: self.ml.set_tags(tags)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None):
        clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and v == v}
        if self.enabled and clean: self.ml.log_metrics(clean, step=step)
        return clean

    def log_dict(self, d: dict, name: str):
        if self.enabled: self.ml.log_dict(d, name)

    def log_figure(self, fig, name: str):
        if self.enabled: self.ml.log_figure(fig, name)

    def log_artifact(self, path: str | Path, folder: str | None = None):
        if self.enabled: self.ml.log_artifact(str(path), folder)

    def log_artifacts(self, path: str | Path, folder: str | None = None):
        if self.enabled: self.ml.log_artifacts(str(path), folder)

    def set_tags(self, tags: dict):
        if self.enabled: self.ml.set_tags({k: str(v) for k, v in tags.items()})

    def end(self, status: str = "FINISHED"):
        if self.enabled and self.ml.active_run(): self.ml.end_run(status=status)
