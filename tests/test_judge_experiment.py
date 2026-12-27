"""CPU tests of the judge experiment framework: config loading, loss/metric registries, logging names, and equality with the old listwise7 loss."""
import random
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

from svg_drawer.judge.experiment import LOSSES, METRICS, Context, LossMixture, MetricSuite, Scored, load_config
from svg_drawer.dataset.mix.series import Series, TargetLadder

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "configs/judge/reference.yaml"


def series(levels):
    return Series("pid0", "train", "other", levels, [None] * len(levels), {"instruction": "x", "items": [{}]})


class Recorder:
    enabled = True
    def __init__(self): self.logged = {}
    def log_metrics(self, m, step=None): self.logged.update(m)


def test_config_loads_and_overrides():
    c = load_config(REF, ["optim.lr=1e-4", "losses.calibration.weight=0.5", "data.keep_noise=0.5"])
    assert c.optim.lr == 1e-4 and c.losses["calibration"]["weight"] == .5 and c.data.keep_noise == .5 and c.data.targets.finished == .9
    with pytest.raises(KeyError): load_config(REF, ["optim.lrr=1"])
    assert set(c.losses) <= set(LOSSES) and set(c.metrics) <= set(METRICS)


@pytest.mark.parametrize("levels", [[-5, -4, -3, -2, -1, 0, 1, 2, 3], [-4, -3, -2, -1, 0, 1, 2, 3, 4], [-5, -1, 0, 2, 3]])
def test_reference_loss_equals_listwise7(levels):
    sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
    import ruler_train_listwise7 as T7
    a = Namespace(top=.9, prim=.1, cap=.15, tol=.05, margin=.3, w_margin=3., w_hard=1., w_range=1., range_min=.7, w_rank=2., w_cal=1., w_nat=4., nat_min=.8, w_adj=1., adj_margin=.03)
    cfg = load_config(REF, ["losses.wrong_instruction.weight=0", "losses.listwise_rank.subtract_floor=false"])
    mix = LossMixture.from_config(cfg.losses); ctx = Context(targets=TargetLadder(.1, .9, .15))
    for seed in range(5):
        z = torch.randn(len(levels), generator=torch.Generator().manual_seed(seed)) * 2
        s = series(levels); old = T7.terms7({"lv": levels}, z, a)[1]
        new = mix(Scored(s, z), ctx)
        assert torch.allclose(old, new, atol=1e-5), (old, new)


def test_logging_names():
    cfg = load_config(REF, ["losses.wrong_instruction.weight=0"]); mix = LossMixture.from_config(cfg.losses); rec = Recorder()
    ms = MetricSuite.from_config(cfg.metrics, TargetLadder())
    for seed in range(3):
        x = Scored(series([-5, -4, -3, -2, -1, 0, 1, 2, 3]), torch.randn(9, generator=torch.Generator().manual_seed(seed)))
        mix(x, Context(), "val"); ms.update(x, "val")
    ms.update_gate(np.random.rand(30), np.random.rand(30), "gate_select")
    out = mix.flush(rec, "val", 1); out.update(ms.flush(rec, "val", 1)); out.update(ms.flush(rec, "gate_select", 1))
    for k in ["val/loss/total", "val/loss/listwise_rank", "val/loss_weighted/positive_floor", "val/pair_accuracy", "val/pair_accuracy_detail", "val/hard_negative_accuracy",
              "val/score_range_ok", "val/mean_score_finished", "gate_select/spearman_vs_27b", "gate_select/auc_vs_27b"]:
        assert k in rec.logged, k
    w = {t.name: t.weight for t in mix.terms}
    assert abs(sum(out[f"val/loss_weighted/{n}"] for n in w) - out["val/loss/total"]) < 1e-5
    assert all(k.startswith(("val/", "gate_select/")) for k in rec.logged)
    assert not mix.summary("val")   # flushed


def test_level_sampler_keeps_finished():
    from svg_drawer.dataset.mix.series import DataConfig, LevelSampler
    smp = LevelSampler(DataConfig(keep_noise=0, keep_wrong_subject=0, keep_hard_negative=0, keep_primitive=0, keep_part=0), random.Random(0))
    s = smp(series([-5, -4, -3, -2, -1, 0, 1, 2, 3]))
    assert s.levels[-1] == 3 and len(s.levels) == 2


def test_rank_losses_are_zero_at_the_targets():
    from svg_drawer.judge.experiment.losses import target_logits
    ctx = Context(targets=TargetLadder()); s = series([-5, -4, -3, -2, -1, 0, 1, 2, 3])
    zt = target_logits(Scored(s, torch.zeros(9)), ctx)
    for name in ("listwise_rank", "level_pair_rank"):
        t = LOSSES[name](1.0); assert abs(float(t.compute(Scored(s, zt), ctx))) < 1e-5
        assert float(t.compute(Scored(s, zt * 3), ctx)) < 0 < float(t.compute(Scored(s, -zt), ctx))   # sharper than the targets < 0 < reversed


def test_level_pair_rank_ties_inside_groups():
    t = LOSSES["level_pair_rank"](1.0, order_parts=False)
    s = series([-4, -3, -2, -1, 0, 1, 2, 3]); lo, hi = t._pairs(s)
    lv = s.levels; assert all(not (lv[a] <= -3 and lv[b] <= -3) and not (-3 < lv[a] < 0 and -3 < lv[b] < 0) and not (lv[a] in (1, 2) and lv[b] in (1, 2)) for a, b in zip(lo, hi))
    assert len(lo) == 2 * 6 + 2 * 4 + 1 * 3 + 2 * 1   # ws x rest, noise x rest, primitive x rest, parts x finished


def test_style_matched_contrast_and_policy_metrics():
    s = series([-5, -2, 0, 1, 2]); s.policy_positives = ["a", "b"]; t = LOSSES["style_matched_contrast"](1.0); rec = Recorder()
    good = Scored(s, torch.tensor([-3., -2, 0, 1, 2]), torch.tensor([2., 1.])); bad = Scored(s, torch.tensor([3., -2, 0, 1, 2]), torch.tensor([-2., -1.]))
    assert float(t.compute(good, Context())) < .1 < float(t.compute(bad, Context()))
    assert float(t.compute(Scored(s, good.z), Context())) == 0   # no policy logits -> no loss
    ms = MetricSuite.from_config(["policy_pair_accuracy", "mean_score_policy_pair"], TargetLadder()); ms.update(good, "val"); ms.update(bad, "val")
    out = ms.flush(rec, "val", 0)
    assert out["val/policy_pair_accuracy"] == .5 and "val/mean_score_policy_pair_accepted" in out and "val/mean_score_policy_pair_rejected" in out


def test_policy_config_loads():
    c = load_config(ROOT / "configs/judge/policy_contrast.yaml")
    w = {k: v["weight"] for k, v in c.losses.items()}
    assert w["style_matched_contrast"] == 2 and w["listwise_rank"] == 0 and w["score_range"] == 0 and c.data.extra == {"hard_negative": .5, "ladder_only": .25}


def test_extra_override_from_null():
    c = load_config(REF, ["data.extra.hard_negative=0.5"])
    assert c.data.extra == {"hard_negative": .5}
    assert load_config(ROOT / "configs/judge/policy_contrast.yaml", ["data.extra=null"]).data.extra is None


def _fake_pool(monkeypatch):
    from svg_drawer.dataset.mix import series as D
    def mk(i, kind):
        lv = ([-5] if kind != "ladder_only" else []) + [-2, 0, 1, 2]
        s = Series(f"{kind}{i}", "train", "other", lv, [None] * len(lv), {}); s.policy_positives = ["a"] if kind == "policy_pair" else []; return s
    pool = [mk(i, k) for k, n in (("policy_pair", 40), ("hard_negative", 100), ("ladder_only", 30)) for i in range(n)]
    monkeypatch.setattr(D, "load_series", lambda *a, **k: (list(pool), []))
    return D


def test_base_mode_nested_and_fixed_val(monkeypatch):
    D = _fake_pool(monkeypatch); vps = {"policy_pair": 10, "hard_negative": 5, "ladder_only": 5}
    runs = {e: D.make_splits(D.DataConfig(val_per_stratum=vps, extra=dict(e) if e else None), seed=s) for e, s in ((None, 0), ((("hard_negative", .5),), 1), ((("hard_negative", 1.),), 2))}
    a, b = runs[(("hard_negative", .5),)], runs[(("hard_negative", 1.),)]
    va = {s.pid for s in a.val}; assert va == {s.pid for s in b.val} == {s.pid for s in runs[None].val}       # same val for every run and seed
    assert not va & {s.pid for r in runs.values() for s in r.train}                                           # disjoint from every train set
    assert a.stats()["train"]["strata"] == {"policy_pair": 30, "hard_negative": 15, "ladder_only": 0}
    assert {s.pid for s in a.train} < {s.pid for s in b.train}                                                # smaller share = subset
