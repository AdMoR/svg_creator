"""Experiment configuration: one YAML file per experiment (configs/judge/*.yaml), overridable from the command line with key=value.

    name: x3_reference
    experiment: svg_drawer/judge_experiments        # MLflow experiment
    model: {lora_rank: 64, image_size: 1000}
    data: {n_train: 500, colorsvg_fraction: .75, keep_noise: 1., targets: {finished: .9}}
    optim: {lr: 3.0e-5, max_epochs: 2}
    eval: {every_epochs: 1, early_stopping: null}
    losses: {listwise_rank: {weight: 2}, calibration: {weight: 1, include_finished: false}, ...}
    metrics: [pair_accuracy, ...]

`inherit: base.yaml` (path relative to the file) merges the file over another one.
"""
from __future__ import annotations

import copy
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml

from svg_drawer.dataset.mix.series import DataConfig, TargetLadder
from .model import ModelConfig


@dataclass
class OptimConfig:
    lr: float = 3e-5
    weight_decay: float = .01
    grad_accum: int = 4                 # series per optimiser step
    grad_clip: float = 1.0
    warmup_steps: int = 10
    min_lr_ratio: float = .1            # cosine decays to lr * min_lr_ratio ...
    schedule_epochs: float | None = None  # ... over this many epochs (None = max_epochs)
    ema: float = .98                    # EMA of the LoRA weights; evaluation and saving use the EMA weights
    max_epochs: float = 2
    max_series: int | None = None       # fixed budget in series seen (overrides max_epochs): equal compute whatever the train-set size


@dataclass
class EvalConfig:
    every_epochs: float = 1.0           # validation interval
    early_stopping: dict | None = None  # {monitor: val/loss/total, mode: min, patience: 2, min_delta: 0}; None = run max_epochs
    keep: str = "best"                  # best (by early_stopping.monitor, else selection/score) or last
    gate: bool = True                   # evaluate the policy-drawing gate
    log_every_steps: int = 10
    n_example_sheets: int = 6
    selection: list = field(default_factory=lambda: [
        {"metric": "val/pair_accuracy", "transform": "identity"}, {"metric": "val/hard_negative_accuracy", "transform": "identity"},
        {"metric": "val/negative_margin_ok", "transform": "identity"}, {"metric": "val/score_range_ok", "transform": "identity"},
        {"metric": "gate_select/spearman_vs_27b", "transform": "clip0"}, {"metric": "gate_select/false_accept_rate", "transform": "one_minus_5x"},
        {"metric": "gate_select/auc_vs_27b", "transform": "gini"}])


DEFAULT_METRICS = ["pair_accuracy", "fully_ordered", "hard_negative_accuracy", "level_spearman", "calibration_mae", "score_range", "negative_margin_ok", "mean_score",
                   "policy_pair_accuracy", "mean_score_policy_pair", "extra_pair_accuracy",
                   "spearman_vs_27b", "auc_vs_27b", "false_accept_rate", "mean_score_policy"]


@dataclass
class ExperimentConfig:
    name: str = "unnamed"
    experiment: str = "svg_drawer/judge_experiments"
    output_root: str = "data/judge_runs"
    seed: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    losses: dict = field(default_factory=dict)          # loss name -> {weight, params...}
    metrics: list = field(default_factory=lambda: list(DEFAULT_METRICS))
    metric_params: dict = field(default_factory=dict)   # metric name -> params
    tags: dict = field(default_factory=dict)

    def to_dict(self) -> dict: return asdict(self)


def _build(cls, d: dict):
    """Nested dict -> dataclass, rejecting unknown keys (typos fail loudly)."""
    kw = {}; names = {f.name: f for f in fields(cls)}
    for k, v in (d or {}).items():
        if k not in names: raise KeyError(f"{cls.__name__}: unknown key '{k}' (known: {sorted(names)})")
        f = names[k]; default = f.default_factory() if f.default_factory is not MISSING else f.default
        if is_dataclass(default) and isinstance(v, dict): v = _build(type(default), v)
        elif isinstance(v, str) and isinstance(default, (int, float)) and not isinstance(default, bool): v = float(v) if isinstance(default, float) else int(float(v))   # YAML reads 1e-4 as a string
        kw[k] = v
    return cls(**kw)


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _parse_value(s: str):
    v = yaml.safe_load(s)
    if isinstance(v, str):
        try: return float(v)
        except ValueError: pass
    return v


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> ExperimentConfig:
    d = {}
    if path:
        path = Path(path); d = yaml.safe_load(path.read_text()) or {}
        if "inherit" in d:
            parent = (path.parent / d.pop("inherit")).resolve()
            d = _merge(load_config(parent).to_dict(), d)
    for o in overrides or []:
        key, val = o.split("=", 1); cur = d; parts = key.split(".")
        for p in parts[:-1]:
            if cur.get(p) is None: cur[p] = {}   # e.g. data.mix.policy_pair=.5 when mix is null
            cur = cur[p]
        cur[parts[-1]] = _parse_value(val)
    return _build(ExperimentConfig, d)


def save_config(cfg: ExperimentConfig, path: Path):
    path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
