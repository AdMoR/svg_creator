"""Build image + item-label tables from the Qwen4 variations.
images.parquet : image_id, seed_id, split, kind(ref|var|foreign|chaos), svg, target, what, src_seed (for foreign), png path
labels.parquet : image_id, seed_id, item_idx, level, parent, statement, label (1 true / 0 false / -1 unknown), kind
Label policy:  ref -> all 1 | var -> target and its descendants 0, rest -1 (unknown, may or may not be affected) |
               foreign (another sample's reference drawing) -> level>=2 items 0, level-1 -1 | chaos -> all 0."""
from __future__ import annotations

import json, random
import pandas as pd
from .common import CMP, load_samples, descendants, q4_set
from svg_drawer.judge.noise import add_rand
from svg_drawer.common.seeds.render import render_png


def build(split: str, max_var_per_sample: int = 3, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    S = load_samples(split).set_index("seed_id"); rng = random.Random(seed)
    V = {}
    f = CMP / "var" / f"{split}.jsonl"
    for l in f.open():
        o = json.loads(l); good = [v for v in o["variations"] if v["ok"]]
        if good: V[o["seed_id"]] = good[:max_var_per_sample]
    ids = sorted(V); imgs, labs = [], []; Q = [i for i in q4_set() if i in V] if split == "test" else []
    (CMP / "png").mkdir(exist_ok=True, parents=True)

    def add_img(iid, sid, kind, svg, target=-1, what="", src=""):
        png = render_png(svg)
        if png is None: return False
        p = CMP / "png" / f"{iid}.png"; p.write_bytes(png)
        imgs.append({"image_id": iid, "seed_id": sid, "split": split, "kind": kind, "svg": svg, "target": target, "what": what, "src_seed": src, "png": str(p)}); return True

    def add_lab(iid, sid, kind, lab_fn):
        r = S.loc[sid]
        for i, (t, p, l) in enumerate(zip(r.statements, r.parents, r.levels)):
            labs.append({"image_id": iid, "seed_id": sid, "item_idx": i, "level": int(l), "parent": int(p), "statement": t, "label": lab_fn(i, int(l)), "kind": kind})

    for sid in ids:
        r = S.loc[sid]; desc = descendants(list(r.parents))
        add_img(f"{sid}_ref", sid, "ref", r.svg); add_lab(f"{sid}_ref", sid, "ref", lambda i, l: 1)
        for k, v in enumerate(V[sid]):
            iid = f"{sid}_var{k}"
            if add_img(iid, sid, "var", v["svg"], v["target"], v["what"]):
                bad = {v["target"]} | desc[v["target"]]
                add_lab(iid, sid, "var", lambda i, l, bad=bad: 0 if i in bad else -1)
        other = rng.choice([o for o in (Q if sid in Q else ids) if o != sid]); iid = f"{sid}_for"
        if add_img(iid, sid, "foreign", S.loc[other].svg, src=other): add_lab(iid, sid, "foreign", lambda i, l: 0 if l >= 2 else -1)
        iid = f"{sid}_chaos"; svg, _ = add_rand(None, rng)
        if add_img(iid, sid, "chaos", svg): add_lab(iid, sid, "chaos", lambda i, l: 0)
    I, L = pd.DataFrame(imgs), pd.DataFrame(labs)
    I.to_parquet(CMP / f"images_{split}.parquet"); L.to_parquet(CMP / f"labels_{split}.parquet")
    return I, L
