"""Teacher-label policy samples (P1b-style run) against the seed rubric -> V6 on-policy pairs (judge v2 data)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from svg_drawer.generative_svg.teacher.client import Teacher, load_prompt


def label_policy(cfg: dict, p2_run: str, p1b_run: str, out_run: str) -> Path:
    data = Path(cfg["data_dir"])
    ann = pd.read_parquet(data / "p2" / p2_run / "annotations.parquet").set_index("seed_id")
    s = pd.read_parquet(data / "p1b" / p1b_run / "samples.parquet")
    s = s[s.render_path.notna()]
    tc = cfg["teacher"]; t = Teacher(tc["base_url"], tc["model"], tc["parallel"]); vp = load_prompt("svg.verify")
    out = data / "p3" / out_run; out.mkdir(parents=True, exist_ok=True)
    f = out / "pairs_v6.jsonl"
    import json
    done = {json.loads(l)["image_path"] for l in f.read_text().splitlines()} if f.exists() else set()
    with f.open("a") as fh:
        for r in s.itertuples():
            if r.render_path in done:
                continue
            a = ann.loc[r.seed_id]
            items = a.rubric
            labels = t.verify_many(Path(r.render_path).read_bytes(), [i["text"] for i in items], vp)
            for i, lab in zip(items, labels):
                fh.write(json.dumps({"seed_id": r.seed_id, "split": a.split, "image_path": r.render_path, "image_kind": "policy",
                                     "statement": i["text"], "label": bool(lab), "variation_type": "V6", "category": i["category"],
                                     "source_trace_id": ""}) + "\n")
            fh.flush()
    df = pd.DataFrame([json.loads(l) for l in f.read_text().splitlines()])
    df.to_parquet(out / "pairs_v6.parquet", index=False)
    return out
