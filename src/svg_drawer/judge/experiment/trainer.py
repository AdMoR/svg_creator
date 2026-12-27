"""Training loop shared by every judge experiment. An experiment only changes its config (losses, data mix, optimiser, model).

Handles: splits, level sampling, gradient accumulation, warm-up + cosine LR, EMA of the LoRA weights, periodic validation (val loss terms + metrics +
policy-drawing gate + selection score), early stopping, best-checkpoint keeping, resume after a crash (out/state.pt), final test / gate-report
evaluation, example sheets, result.json, and all MLflow logging.

Outputs in <output_root>/<name>/: config.yaml, splits.json, train.log (stdout), state.pt, best_adapter/, adapter/ (final kept weights), result.json.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from svg_drawer.common.config import ROOT

from . import losses as _losses, metrics as _metrics  # noqa: F401  (registers the classes)
from .base import Context, LossMixture, MetricSuite, Scored
from .config import ExperimentConfig, save_config
from svg_drawer.dataset.mix.series import STRATA, LevelSampler, Splits, make_splits, stratum
from .gate import load_gate
from .metrics import selection_score
from .model import Judge
from .reporting import log_score_distribution, log_series_sheets
from .tracking import Tracker


class Experiment:
    def __init__(self, cfg: ExperimentConfig, tracking: bool = True, device: str = "cuda"):
        self.cfg = cfg; self.device = device
        self.out = (ROOT / cfg.output_root / cfg.name) if not Path(cfg.output_root).is_absolute() else Path(cfg.output_root) / cfg.name
        self.out.mkdir(parents=True, exist_ok=True)
        self.tracker = Tracker(cfg.experiment, cfg.name, enabled=tracking)

    # ------------------------------------------------------------------------------------------------------------------ setup
    def setup(self):
        c = self.cfg; random.seed(c.seed); np.random.seed(c.seed); torch.manual_seed(c.seed)
        save_config(c, self.out / "config.yaml")
        self.splits: Splits = make_splits(c.data, c.seed)
        self.gate = load_gate(c.data.gate_limit) if c.eval.gate else {}
        self.judge = Judge(c.model, self.device); self.params = self.judge.trainable
        self.loss = LossMixture.from_config(c.losses)
        if not self.loss.terms: raise ValueError("no active loss term (all weights 0 or losses empty)")
        self.metrics = MetricSuite.from_config(c.metrics, c.data.targets, c.metric_params)
        self.train_policy = any(t.uses_policy for t in self.loss.terms)
        self.train_kinds = sorted({t.kind for t in self.loss.terms if t.kind})
        missing = set(self.train_kinds) - set(c.data.pair_kinds)
        if missing: raise ValueError(f"losses use pair kinds {sorted(missing)} not loaded: add them to data.pair_kinds")
        self.ctx = Context(self.judge, c.data.targets, self.splits.train, random.Random(c.seed + 11))
        self.sampler = LevelSampler(c.data, random.Random(c.seed + 13))
        o = c.optim; n = len(self.splits.train); self.steps_per_epoch = -(-n // o.grad_accum)
        horizon = (o.max_series / o.grad_accum) if (o.max_series and not o.schedule_epochs) else (o.schedule_epochs or o.max_epochs) * self.steps_per_epoch
        self.opt = torch.optim.AdamW(self.params, lr=o.lr, weight_decay=o.weight_decay)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda t: min(1., (t + 1) / max(1, o.warmup_steps)) * (o.min_lr_ratio + (1 - o.min_lr_ratio) * .5 * (1 + math.cos(math.pi * min(1., t / horizon)))))
        self.ema = [p.detach().clone() for p in self.params]; self.best_ema = None
        self.state = {"seen": 0, "step": 0, "best": None, "bad": 0, "history": []}
        self._resume()

    def _resume(self):
        f = self.out / "state.pt"
        if not f.exists(): return
        st = torch.load(f, map_location=self.device, weights_only=False)
        for p, w in zip(self.params, st["params"]): p.data.copy_(w)
        self.ema, self.best_ema = st["ema"], st["best_ema"]; self.opt.load_state_dict(st["opt"]); self.sched.load_state_dict(st["sched"]); self.state = st["state"]
        print(f"RESUMED at {self.state['seen']} series (epoch {self.state['seen'] / len(self.splits.train):.2f})", flush=True)

    def _save_state(self):
        tmp = self.out / "state.pt.tmp"
        torch.save({"params": [p.detach().clone() for p in self.params], "ema": self.ema, "best_ema": self.best_ema, "opt": self.opt.state_dict(), "sched": self.sched.state_dict(), "state": self.state}, tmp)
        tmp.replace(self.out / "state.pt")

    # ------------------------------------------------------------------------------------------------------------- EMA helpers
    def _swap_in(self, weights):
        old = [p.detach().clone() for p in self.params]
        for p, w in zip(self.params, weights): p.data.copy_(w)
        return old

    def _restore(self, old):
        for p, w in zip(self.params, old): p.data.copy_(w)

    # -------------------------------------------------------------------------------------------------------------- evaluation
    def _z_policy(self, s, sample: bool):
        """Logits of the 27B-accepted policy drawings of a series with a policy pair (data.policy_positives_per_series random ones when sample=True)."""
        if not s.has_policy_pair: return None
        ims = self.ctx.rng.sample(s.policy_positives, min(self.cfg.data.policy_positives_per_series, len(s.policy_positives))) if sample else s.policy_positives
        return self.judge.score_series(ims, s.rubric)

    def _z_pairs(self, s, kinds, sample: bool) -> dict:
        """kind -> (z_positive, z_negative) for the series' extra pairs (one random pair per kind when sample=True)."""
        out = {}
        for k in kinds:
            P = s.pairs.get(k)
            if not P: continue
            P = [self.ctx.rng.choice(P)] if sample else P
            out[k] = (self.judge.score_series([p for p, _ in P], s.rubric), self.judge.score_series([n for _, n in P], s.rubric))
        return out

    @torch.no_grad()
    def evaluate(self, splits: tuple[str, ...], gate_halves: tuple[str, ...], step: int, weights=None, keep_scores: bool = False) -> dict:
        """Evaluate (EMA weights by default) and log everything at `step`. Returns {metric key: value} (+ '_scores' when keep_scores)."""
        old = self._swap_in(weights if weights is not None else self.ema); self.judge.model.eval(); out = {}; scores = {}
        try:
            for split in splits:
                S = getattr(self.splits, split); Z = []
                for s in S:
                    x = Scored(s, self.judge.score_series(s.images, s.rubric), self._z_policy(s, sample=False), self._z_pairs(s, self.cfg.data.pair_kinds, sample=False))
                    self.loss(x, self.ctx, split); Z.append(x.z.float().cpu().numpy())
                    self.metrics.update(x, split); self.metrics.update(x, f"{split}_{stratum(s)}")   # whole split + per stratum (val_policy_pair, ...)
                out.update(self.loss.flush(self.tracker, split, step)); out.update(self.metrics.flush(self.tracker, split, step)); scores[split] = Z
                for k in STRATA: out.update(self.metrics.flush(self.tracker, f"{split}_{k}", step))
            for half in gate_halves:
                D = self.gate.get(half, [])
                if not D: continue
                p = np.array([float(torch.sigmoid(self.judge.z(d.image, d.rubric))) for d in D]); q = np.array([d.p27 for d in D]); split = f"gate_{half}"
                self.metrics.update_gate(p, q, split); out.update(self.metrics.flush(self.tracker, split, step)); out[f"{split}/n"] = len(D); scores[split] = p
            if "val" in splits:
                sc, terms = selection_score(out, self.cfg.eval.selection); out["selection/score"] = sc; out.update({f"selection/{k.replace('/', '.')}": v for k, v in terms.items()})
                self.tracker.log_metrics({k: v for k, v in out.items() if k.startswith("selection/")}, step)
        finally:
            self._restore(old); self.judge.model.train()
        if keep_scores: out["_scores"] = scores
        return out

    def _monitor(self, r: dict) -> tuple[float, str]:
        es = self.cfg.eval.early_stopping or {}; key = es.get("monitor", "selection/score" if not es else "val/loss/total"); mode = es.get("mode", "min" if "loss" in key else "max")
        v = r[key]; return (v if mode == "min" else -v), key

    # ----------------------------------------------------------------------------------------------------------------- train
    def train(self):
        c = self.cfg; o = c.optim; st = self.state; tr = self.splits.train; n = len(tr); t0 = time.time() - st.get("seconds", 0)
        ev = max(o.grad_accum, int(round(c.eval.every_epochs * n / o.grad_accum)) * o.grad_accum); max_seen = int(o.max_series or o.max_epochs * n)
        es = c.eval.early_stopping; patience = es.get("patience", 2) if es else None; min_delta = es.get("min_delta", 0.) if es else 0.
        print(f"series: {json.dumps(self.splits.stats())}; eval every {ev} series ({ev / n:.3f} epoch); max {max_seen} series ({max_seen / n:.2f} epochs); losses {self.loss.describe()}", flush=True)
        next_eval = (st["seen"] // ev + 1) * ev; ep = st["seen"] // n; stop = False; acc = 0
        self.judge.model.train()
        while not stop and st["seen"] < max_seen:
            order = list(range(n)); random.Random(c.seed * 1000 + ep).shuffle(order)
            for i in range(st["seen"] - ep * n, n):
                s = self.sampler(tr[order[i]]); x = Scored(s, self.judge.score_series(s.images, s.rubric), self._z_policy(s, sample=True) if self.train_policy else None, self._z_pairs(s, self.train_kinds, sample=True))
                (self.loss(x, self.ctx, "train") / o.grad_accum).backward(); st["seen"] += 1; acc += 1
                if acc < o.grad_accum and i + 1 < n: continue
                acc = 0; torch.nn.utils.clip_grad_norm_(self.params, o.grad_clip); self.opt.step(); self.sched.step(); self.opt.zero_grad(); st["step"] += 1
                with torch.no_grad():
                    for p, e in zip(self.params, self.ema): e.mul_(o.ema).add_(p.detach(), alpha=1 - o.ema)
                if st["step"] % c.eval.log_every_steps == 0:
                    m = self.loss.flush(self.tracker, "train", st["step"]); self.tracker.log_metrics({"optim/lr": self.sched.get_last_lr()[0], "optim/epoch": st["seen"] / n, "time/seconds": time.time() - t0}, st["step"])
                    print(f"epoch {st['seen'] / n:.3f} step {st['step']} " + " ".join(f"{k.split('/')[-1]} {v:.4f}" for k, v in m.items() if "/loss/" in k) + f" {time.time() - t0:.0f}s", flush=True)
                if st["seen"] >= next_eval or st["seen"] >= max_seen:
                    next_eval = (st["seen"] // ev + 1) * ev
                    r = self.evaluate(("val",), ("select",), st["step"]); score, key = self._monitor(r)
                    better = st["best"] is None or score < st["best"] - min_delta
                    if better:
                        st["best"] = score; st["bad"] = 0; self.best_ema = [e.detach().clone() for e in self.ema]
                        old = self._swap_in(self.ema); self.judge.save(self.out / "best_adapter"); self._restore(old)
                    else: st["bad"] += 1
                    st["history"].append({"epoch": round(st["seen"] / n, 3), "step": st["step"], key: r[key], "selection/score": r.get("selection/score"), "new_best": better})
                    st["seconds"] = time.time() - t0
                    self.tracker.log_metrics({"optim/epoch": st["seen"] / n, f"best/{key}": abs(st["best"])}, st["step"])
                    print(f"EVAL epoch {st['seen'] / n:.3f} {key} {r[key]:.4f} {'NEW BEST' if better else 'no improvement ' + str(st['bad'])} " + " ".join(f"{k} {v:.3f}" for k, v in r.items() if k in ("val/loss/total", "val/pair_accuracy", "val/hard_negative_accuracy", "val/policy_pair_accuracy", "gate_select/spearman_vs_27b", "selection/score")), flush=True)
                    self._save_state()
                    if (patience and st["bad"] >= patience) or st["seen"] >= max_seen: stop = True; break
            if stop: break
            ep += 1
        print(f"STOP at epoch {st['seen'] / n:.3f} ({'early stopping' if patience and st['bad'] >= patience else 'max epochs'})", flush=True)
        return time.time() - t0

    # ----------------------------------------------------------------------------------------------------------------- final
    def finish(self, seconds: float):
        c = self.cfg; w = self.best_ema if (c.eval.keep == "best" and self.best_ema is not None) else self.ema
        final_step = self.state["step"] + 1
        r = self.evaluate(("val", "test"), ("select", "report"), final_step, weights=w, keep_scores=True); scores = r.pop("_scores")
        old = self._swap_in(w); self.judge.save(self.out / "adapter"); self._restore(old)
        final = {f"final/{k}": v for k, v in r.items()}; self.tracker.log_metrics(final)
        rs = random.Random(1); te = self.splits.test; idx = rs.sample(range(len(te)), min(c.eval.n_example_sheets, len(te)))
        log_series_sheets(self.tracker, "final", [te[i] for i in idx], [scores["test"][i] for i in idx], c.data.targets); log_score_distribution(self.tracker, "final", te, scores["test"], c.data.targets)
        res = {"name": c.name, "stopped_epoch": round(self.state["seen"] / max(1, len(self.splits.train)), 3), "seconds": round(seconds), "history": self.state["history"], "final": r,
               "losses": self.loss.describe(), "data": self.splits.stats(), "config": c.to_dict()}
        (self.out / "result.json").write_text(json.dumps(res, indent=1, default=str))
        self.tracker.log_artifact(self.out / "result.json"); self.tracker.log_artifact(self.out / "config.yaml"); self.tracker.set_tags({"selection_score": round(r.get("selection/score", 0), 4)})
        print("DONE", c.name, "selection/score", round(r.get("selection/score", 0), 4), flush=True); return res

    def run(self):
        self.setup()
        self.tracker.start({**self.cfg.to_dict(), "derived": {"n_train": len(self.splits.train), "steps_per_epoch": self.steps_per_epoch, "trainable_params": sum(p.numel() for p in self.params)}},
                           tags={"losses": ",".join(f"{k}={v:g}" for k, v in self.loss.describe().items()), "resumed": str(self.state["seen"] > 0), **self.cfg.tags})
        self.tracker.log_dict({k: [s.pid for s in getattr(self.splits, k)] for k in ("train", "val", "test")}, "splits.json"); self.tracker.log_dict(self.splits.stats(), "dataset_stats.json")
        try:
            if self.state["seen"] == 0: self.evaluate(("val",), ("select",), 0)   # untrained reference point
            res = self.finish(self.train())
        except BaseException:
            self.tracker.end("FAILED"); raise
        self.tracker.end(); return res
