"""Base classes. A loss term or a metric only implements its computation; buffering, averaging and MLflow logging live here.

    class MyLoss(LossTerm):
        name = "my_loss"                       # logged as <split>/loss/my_loss and <split>/loss_weighted/my_loss
        def __init__(self, weight=1.0, margin=.1): super().__init__(weight); self.margin = margin
        def compute(self, x: Scored, ctx: Context) -> torch.Tensor: ...

    class MyMetric(SeriesMetric):
        name = "my_metric"                     # logged as <split>/my_metric (or <split>/my_metric_<suffix> for several values)
        def values(self, x: Scored) -> dict[str, list[float]]: return {"": [...]}   # per-series observations, averaged at flush

Subclasses register themselves by `name`; configs refer to them by that name.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import torch

from svg_drawer.dataset.mix.series import Series, TargetLadder

LOSSES: dict[str, type["LossTerm"]] = {}
METRICS: dict[str, type["Metric"]] = {}


@dataclass
class Scored:
    """A series and the judge's logits for its images (ascending level order); p = P(yes) = sigmoid(z).
    z_policy: logits of the series' 27B-accepted policy drawings (scored only when the series has a policy pair and a term or metric uses them)."""
    series: Series
    z: torch.Tensor
    z_policy: torch.Tensor | None = None
    z_pairs: dict = field(default_factory=dict)   # extra pair kind -> (z_positive, z_negative), scored when a term or metric uses that kind

    @property
    def p(self) -> torch.Tensor: return torch.sigmoid(self.z)


@dataclass
class Context:
    """What a loss term may need besides the scored series: the judge (extra forward passes), the target ladder, the training pool, an RNG."""
    judge: Any = None
    targets: TargetLadder = field(default_factory=TargetLadder)
    pool: list = field(default_factory=list)
    rng: Any = None


class Logged:
    """Buffers observations per split and logs their means to the tracker."""

    def __init__(self):
        self._buf: dict[tuple[str, str], list[float]] = defaultdict(list)

    def record(self, split: str, key: str, value: float):
        self._buf[(split, key)].append(float(value))

    def summary(self, split: str) -> dict[str, float]:
        return {k: float(np.mean(v)) for (s, k), v in self._buf.items() if s == split and v}

    def flush(self, tracker, split: str, step: int | None) -> dict[str, float]:
        out = self.summary(split)
        for key in [k for k in self._buf if k[0] == split]: del self._buf[key]
        if tracker is not None: tracker.log_metrics(out, step)
        return out


# ------------------------------------------------------------------------------------------------------------------------------- losses
class LossTerm(Logged):
    name: ClassVar[str] = ""
    extra_forward: ClassVar[bool] = False   # True when compute() runs the judge again (costs time)
    uses_policy: ClassVar[bool] = False     # True when compute() reads Scored.z_policy (the trainer then scores the accepted policy drawings)
    kind: str | None = None                 # extra pair kind read from Scored.z_pairs (pair_contrast:<kind>)

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        if cls.name: LOSSES[cls.name] = cls

    def __init__(self, weight: float = 1.0):
        super().__init__(); self.weight = float(weight)

    def compute(self, x: Scored, ctx: Context) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, x: Scored, ctx: Context, split: str = "train") -> torch.Tensor:
        v = self.compute(x, ctx)
        v = v if torch.is_tensor(v) else x.z.new_tensor(float(v))
        self.record(split, f"{split}/loss/{self.name}", v.detach()); self.record(split, f"{split}/loss_weighted/{self.name}", self.weight * v.detach())
        return self.weight * v


class LossMixture(Logged):
    """Weighted sum of loss terms. Terms with weight 0 are dropped (never computed)."""

    def __init__(self, terms: list[LossTerm]):
        super().__init__(); self.terms = [t for t in terms if t.weight != 0]

    @classmethod
    def from_config(cls, cfg: dict[str, dict]) -> "LossMixture":
        terms = []
        for name, params in cfg.items():
            base, _, kind = name.partition(":")          # "pair_contrast:hard_edit" -> class pair_contrast, kind hard_edit
            if base not in LOSSES: raise KeyError(f"unknown loss '{base}', known: {sorted(LOSSES)}")
            terms.append(LOSSES[base](**(params or {}), **({"kind": kind} if kind else {})))
        return cls(terms)

    def __call__(self, x: Scored, ctx: Context, split: str = "train") -> torch.Tensor:
        total = sum(t(x, ctx, split) for t in self.terms)
        self.record(split, f"{split}/loss/total", total.detach()); return total

    def flush(self, tracker, split: str, step: int | None) -> dict[str, float]:
        out = super().flush(None, split, step)
        for t in self.terms: out.update(t.flush(None, split, step))
        if tracker is not None: tracker.log_metrics(out, step)
        return out

    def describe(self) -> dict[str, float]: return {t.name: t.weight for t in self.terms}


# ------------------------------------------------------------------------------------------------------------------------------ metrics
class Metric(Logged):
    name: ClassVar[str] = ""
    kind: ClassVar[str] = "series"   # "series": update(Scored) per val/test series; "gate": update_gate(p_judge, p_27b) once per gate half
    uses_policy: ClassVar[bool] = False  # reads Scored.z_policy; only these run on the val_policy split

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        if cls.name: METRICS[cls.name] = cls

    def __init__(self, targets: TargetLadder | None = None, **params):
        super().__init__(); self.targets = targets or TargetLadder(); self.params = params

    def key(self, split: str, suffix: str = "") -> str:
        return f"{split}/{self.name}{'_' + suffix if suffix else ''}"


class SeriesMetric(Metric):
    kind = "series"

    def values(self, x: Scored) -> dict[str, list[float]]:
        """suffix -> observations for this series ('' = the metric itself)."""
        raise NotImplementedError

    def update(self, x: Scored, split: str):
        with torch.no_grad():
            for suffix, vals in self.values(x).items():
                for v in vals: self.record(split, self.key(split, suffix), v)


class GateMetric(Metric):
    kind = "gate"

    def value(self, p: np.ndarray, q: np.ndarray) -> float:
        """p = judge P(yes) on the policy drawings, q = Qwen 27B P(yes) on the same drawings."""
        raise NotImplementedError

    def update_gate(self, p: np.ndarray, q: np.ndarray, split: str):
        self.record(split, self.key(split), self.value(p, q))


class MetricSuite:
    def __init__(self, metrics: list[Metric]):
        self.series = [m for m in metrics if m.kind == "series"]; self.gate = [m for m in metrics if m.kind == "gate"]

    @classmethod
    def from_config(cls, names: list[str], targets: TargetLadder, params: dict | None = None) -> "MetricSuite":
        params = params or {}
        for n in names:
            if n not in METRICS: raise KeyError(f"unknown metric '{n}', known: {sorted(METRICS)}")
        return cls([METRICS[n](targets, **params.get(n, {})) for n in names])

    def update(self, x: Scored, split: str):
        for m in self.series: m.update(x, split)

    def update_gate(self, p, q, split: str):
        for m in self.gate: m.update_gate(p, q, split)

    def flush(self, tracker, split: str, step: int | None) -> dict[str, float]:
        out = {}
        for m in self.series + self.gate: out.update(m.flush(None, split, step))
        if tracker is not None: tracker.log_metrics(out, step)
        return out
