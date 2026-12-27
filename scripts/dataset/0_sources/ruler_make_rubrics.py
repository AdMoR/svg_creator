"""OPTIONAL (the paper's own 30k rubrics are used by default, see ruler_import_paper.py). Write RULER rubrics for our caption prompts (6 weighted items per prompt, from the text instruction only) with DeepSeek V4.1 Flash through the OpenRouter
BATCH API (about $0.00013-0.0005 per rubric, measured 400 in / 765 out tokens). Run ONCE on the machine with the API key; the output is committed to the repo.

  train prompts : data/rl/A.parquet        (ColorSVG captions not used in SFT)  -> ruler/rubrics/train.jsonl
  eval prompts  : data/rl/C_coarse.parquet (held-out captions)                  -> ruler/rubrics/eval.jsonl
Each line: {"id", "instruction", "items": [{"title","description","guide"} x6]}. Resumable (skips ids already written).

usage: OPENROUTER_API_KEY=... python scripts/dataset/0_sources/ruler_make_rubrics.py [--n-train 2000] [--n-eval 200] [--chunk 500]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
import hr_deepseek_batch as hb  # noqa: E402  (BatchClient, make_req, content)
from svg_drawer.generative_svg.rl.ruler_judge import RUBRIC_PROMPT  # noqa: E402

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {"items": {
    "type": "array", "minItems": 6, "maxItems": 6, "items": {"type": "object", "additionalProperties": False, "required": ["title", "description", "guide"],
    "properties": {"title": {"type": "string"}, "description": {"type": "string"}, "guide": {"type": "string"}}}}}}


def run(split: str, src: Path, n: int, out: Path, chunk: int, run_dir: Path) -> None:
    d = pd.read_parquet(src).head(n)
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    todo = d[~d.seed_id.isin(done)]
    print(f"{split}: {len(d)} prompts, {len(done)} done, {len(todo)} to do", flush=True)
    client = hb.BatchClient(run_dir)
    for ci, part in hb.chunked(list(todo.itertuples()), chunk):
        reqs = [hb.make_req(f"rub_{r.seed_id}", [{"type": "text", "text": RUBRIC_PROMPT.format(q=r.description)}], SCHEMA, 1500, "none") for r in part]
        b = client.submit(reqs, f"{split}_{ci:03d}"); client.wait(b, f"{split}_{ci:03d}"); rows = {x["custom_id"]: x for x in client.results(b, f"{split}_{ci:03d}")}
        bad = 0
        with out.open("a") as f:
            for r in part:
                o, err = hb.content(rows.get(f"rub_{r.seed_id}"))
                if o and len(o.get("items", [])) == 6:
                    f.write(json.dumps({"id": r.seed_id, "instruction": r.description, "items": o["items"]}) + "\n")
                else:
                    bad += 1
        print(f"{split} chunk {ci}: {len(part) - bad} ok, {bad} failed (re-run to retry)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n-train", type=int, default=2000); ap.add_argument("--n-eval", type=int, default=200); ap.add_argument("--chunk", type=int, default=500)
    a = ap.parse_args(); out = ROOT / "ruler" / "rubrics"; out.mkdir(parents=True, exist_ok=True); rd = ROOT / "data" / "ruler_batch"; rd.mkdir(parents=True, exist_ok=True)
    run("eval", ROOT / "data/rl/C_coarse.parquet", a.n_eval, out / "eval.jsonl", a.chunk, rd)
    run("train", ROOT / "data/rl/A.parquet", a.n_train, out / "train.jsonl", a.chunk, rd)
