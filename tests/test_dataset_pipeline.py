"""CPU tests of the dataset pipeline: visual tags, pair-generator registry and runner, pair_contrast wiring, tag-based base shares."""
import pytest
import torch

from svg_drawer.dataset.samples import Sample
from svg_drawer.dataset.tagging.visual import visual_tags

BW = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1000"><path fill="#000000" d="M100 100 L400 100 L400 400 Z M500 500 L900 500 L900 900 Z"/><path fill="#ffffff" d="M200 600 L300 600 L300 700 Z"/></svg>'
COL = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1000"><path fill="#e03131" d="M100 100 L500 100 L500 500 Z"/><path fill="#2f9e44" d="M500 500 L900 500 L900 900 Z"/><path style="fill:#1971c2" d="M100 700 L300 700 L300 900 Z"/></svg>'


def sample(svg, sid="s1"):
    return Sample(sid, "paper", "icon", "train", "a test drawing", [{"title": "Test Concept Readability", "description": "d", "guide": "g"}], svg)


def test_visual_tags():
    a, b = visual_tags(BW), visual_tags(COL)
    assert a["colour"] == "bw" and a["n_shapes"] == 3 and a["shape_bin"] == "2-4"
    assert b["colour"] == "few" and b["n_non_grey"] == 3 and b["n_shapes"] == 3


def test_concept_from_title():
    assert sample(BW).concept == "Test"


def test_registry_and_abstract():
    from svg_drawer.dataset.pairs import GENERATORS, PairGenerator
    assert {"hard_edit", "noise", "wrong_subject_matched", "policy"} <= set(GENERATORS)
    with pytest.raises(TypeError): PairGenerator()


def test_runner_noise_and_hard_edit(tmp_path, monkeypatch):
    from svg_drawer.dataset.pairs import GENERATORS, GenContext, InkLabeler, run_generator
    from svg_drawer.dataset.pairs import base as B
    monkeypatch.setattr(B, "NATURAL_DIR", tmp_path / "natural"); monkeypatch.setattr(B, "ROOT", tmp_path)
    S = [sample(COL, "a"), sample(BW, "b")]
    ctx = GenContext(tmp_path / "noise"); st = run_generator(GENERATORS["noise"](), S, ctx)
    assert st["pairs"] == 2 and (tmp_path / "noise" / "pairs.jsonl").exists()
    assert run_generator(GENERATORS["noise"](), S, ctx)["samples"] == 0          # resumable
    ctx = GenContext(tmp_path / "hard_edit", InkLabeler()); st = run_generator(GENERATORS["hard_edit"](max_calls=8), S, ctx)
    assert st["pairs"] + sum(st["skipped"].values()) >= 2 and st["labeler_calls"] > 0


def test_pair_contrast_term():
    from svg_drawer.dataset.mix.series import Series
    from svg_drawer.judge.experiment import Context, LossMixture, Scored
    mix = LossMixture.from_config({"pair_contrast:hard_edit": {"weight": 1.0}})
    t = mix.terms[0]; assert t.name == "pair_contrast_hard_edit" and t.kind == "hard_edit"
    s = Series("p", "train", "other", [0, 1, 2], [None] * 3, {})
    good = Scored(s, torch.zeros(3), z_pairs={"hard_edit": (torch.tensor([3.]), torch.tensor([-3.]))})
    bad = Scored(s, torch.zeros(3), z_pairs={"hard_edit": (torch.tensor([-3.]), torch.tensor([3.]))})
    assert float(t.compute(good, Context())) < .1 < float(t.compute(bad, Context())) and float(t.compute(Scored(s, torch.zeros(3)), Context())) == 0
    with pytest.raises(ValueError): LossMixture.from_config({"pair_contrast": {"weight": 1.0}})


def test_base_tag_shares(monkeypatch):
    from svg_drawer.dataset.mix import series as D
    def mk(i, colour):
        s = D.Series(f"p{i}", "train", "other", [-5, -2, 0, 1, 2], [None] * 5, {}); s.policy_positives = ["a"]; s.tags = {"colour": colour}; return s
    pool = [mk(i, "bw" if i % 4 == 0 else "multi") for i in range(80)]
    monkeypatch.setattr(D, "load_series", lambda *a, **k: (list(pool), []))
    cfg = D.DataConfig(val_per_stratum={"policy_pair": 0}, extra={}, base_fraction=.5, base_tag_shares={"colour": {"bw": .5, "multi": .5}})
    tr = D.make_splits(cfg).train
    assert sum(s.tags["colour"] == "bw" for s in tr) == 20 == sum(s.tags["colour"] == "multi" for s in tr)
