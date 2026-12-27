"""Rubric dataset builder.
 1. select: sentence_svg_10k SVGs -> render, filter, dedup -> data/hr/seeds.parquet (+renders)
 2. annotate: Haiku writes an instruct_svg-style instruction from the render, then a hierarchical rubric from
    (instruction, render); every item is verified against the reference render, failed items prune their subtree.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from svg_drawer.common.seeds.render import Renderer, png_to_array
from svg_drawer.generative_svg.teacher.anthropic_client import AnthropicTeacher
from svg_drawer.generative_svg.teacher.client import load_prompt
from .schema import RUBRIC_SCHEMA, normalise, prune, valid_final

SRC = "ColorSVG-100K/test.json"  # 2000 coloured SVGs with a `category`; (v0 used sentence_svg_10k by mistake)
INSTR = "data/extra/instruct_svg/data/train-00000-of-00001-bcc6c3fc2909ba85.parquet"

INSTR_PROMPT = """Write the instruction for this image, in the style of this dataset of image captions:
{examples}

The object category is "{category}" (a hint, you need not use the word).

Rules: ONE sentence, 8-20 words, main subject first, only the most salient colours and objects, purely visual (what is drawn, main colours, style, and background if notable). Do not mention SVG, vector, code or coordinates. Do not copy an example."""

RUBRIC_PROMPT = """A model will be asked to draw this instruction as an SVG:
"{instruction}"
The attached image is a reference drawing for it. Write a HIERARCHICAL checklist of statements that a drawing of this instruction must satisfy. Every statement must be TRUE for the reference image.

Three levels, organised from the whole drawing down to details:
- level 1 (2-3 items): overall organisation of the drawing: what kind of scene/composition it is, how many main elements there are, background, overall style or palette.
- level 2 (2-4 items): one item per specific object/element that must be visible ("A crescent moon is visible"). parent = a level-1 item.
- level 3 (3-6 items, at most 2 per object): details and format of ONE object: its colour, shape, parts, relative position, count of parts, line quality (even / straight / smooth lines), size relative to other things. parent = the level-2 item of that object.

Rules:
- Items form a tree. A child is only meaningful if its parent is true, but each statement must still be self-contained and name its subject explicitly (write "The moon's outline is smooth and even", never "Its lines are even").
- Atomic: one checkable fact per item. Checkable from a 384 px render by someone who has not seen the instruction. No negations, no mood or intent words.
- Robust to valid redraws: relative positions ("upper left", "left of"), colour families ("yellow") not hex codes.
- ids: "1","2",... unique. level-1 items have parent "".
Return only the JSON."""


def select(cfg: dict, n_candidates: int = 1300, out_name: str = "seeds") -> Path:
    import imagehash
    from PIL import Image
    import io

    out = Path(cfg["data_dir"]) / "hr"
    (out / "renders").mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(json.load(open(SRC))).reset_index().rename(columns={"index": "row", "svg": "svg_code", "category": "sentence"})
    df = df[~df.svg_code.str.contains(r"<text\b|<image\b|<foreignObject", regex=True) & (df.svg_code.str.len() < 60000)]
    df = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    df = df[df.groupby("sentence").cumcount() < 3].reset_index(drop=True)  # at most 3 per category (diversity)
    rend = Renderer(8, cfg["render"]["size"], cfg["render"]["background"], cfg["render"]["timeout_s"])
    rows, hashes = [], []
    B = 200
    for s in range(0, len(df), B):
        chunk = df.iloc[s:s + B]
        pngs = rend.render_many(chunk.svg_code.tolist())
        for r, png in zip(chunk.itertuples(), pngs):
            if png is None:
                continue
            if png_to_array(png).std() < 8.0:
                continue
            h = imagehash.phash(Image.open(io.BytesIO(png)))
            if any(h - o <= 4 for o in hashes):
                continue
            hashes.append(h)
            sid = f"hr{len(rows):04d}"
            (out / "renders" / f"{sid}.png").write_bytes(png)
            rows.append({"seed_id": sid, "src_row": int(r.row), "svg": r.svg_code, "category": r.sentence})
        if len(rows) >= n_candidates:
            break
    rend.close()
    seeds = pd.DataFrame(rows[:n_candidates])
    f = out / f"{out_name}.parquet"
    seeds.to_parquet(f)
    print("selected", len(seeds), "->", f)
    return f


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def annotate(cfg: dict, limit: int | None = None, workers: int = 6, target: int = 1000) -> Path:
    out = Path(cfg["data_dir"]) / "hr"
    seeds = pd.read_parquet(out / "seeds.parquet")
    if limit:
        seeds = seeds.head(limit)
    ex_pool = pd.read_parquet(INSTR, columns=["input"]).input.tolist()
    rng = np.random.default_rng(0)
    shard = out / "annotations.jsonl"
    done = {json.loads(l)["seed_id"] for l in shard.read_text().splitlines() if l.strip()} if shard.exists() else set()
    todo = [r for r in seeds.itertuples() if r.seed_id not in done]
    teacher = AnthropicTeacher(parallel=4)
    vprompt = load_prompt("svg.verify")
    isch = {"type": "object", "properties": {"instruction": {"type": "string"}}, "required": ["instruction"]}
    seeds_ex = {r.seed_id: rng.choice(ex_pool, 8, replace=False).tolist() for r in todo}

    def work(r):
        try:
            png = (out / "renders" / f"{r.seed_id}.png").read_bytes()
            instr = _clean(teacher.annotate(png, INSTR_PROMPT.format(category=r.category, examples="\n".join(f"- {e}" for e in seeds_ex[r.seed_id])), isch)["instruction"])
            raw = teacher.annotate(png, RUBRIC_PROMPT.format(instruction=instr), RUBRIC_SCHEMA)["items"]
            items = normalise([{**i, "text": _clean(i["text"])} for i in raw])
            if items is None:
                return {"seed_id": r.seed_id, "status": "bad_tree", "instruction": instr}
            ok = teacher.verify_many(png, [i["text"] for i in items], vprompt)
            kept = prune(items, ok)
            rec = {"seed_id": r.seed_id, "instruction": instr, "n_generated": len(items), "dropped": [i["text"] for i, o in zip(items, ok) if not o]}
            if not valid_final(kept):
                return {**rec, "status": "too_few"}
            return {**rec, "status": "ok", "rubric": kept}
        except Exception as e:
            return {"seed_id": r.seed_id, "status": "error", "err": repr(e)[:200]}

    n_ok = sum(1 for l in shard.read_text().splitlines() if '"status": "ok"' in l) if shard.exists() else 0
    with ThreadPoolExecutor(workers) as ex, open(shard, "a") as fh:
        for k, rec in enumerate(ex.map(work, todo), 1):
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            n_ok += rec["status"] == "ok"
            if k % 25 == 0:
                print(f"{k}/{len(todo)} ok={n_ok}", flush=True)
            if n_ok >= target:
                ex.shutdown(wait=False, cancel_futures=True)
                break
    return shard


def finalize(cfg: dict, target: int = 1000) -> Path:
    """annotations.jsonl -> dataset.parquet (first `target` ok seeds) with train/test halves balanced on reference size."""
    out = Path(cfg["data_dir"]) / "hr"
    seeds = pd.read_parquet(out / "seeds.parquet").set_index("seed_id")
    recs = [json.loads(l) for l in (out / "annotations.jsonl").read_text().splitlines() if l.strip()]
    ok = [r for r in recs if r["status"] == "ok"][:target]
    df = pd.DataFrame(ok)
    df["ref_chars"] = [len(seeds.loc[s, "svg"]) for s in df.seed_id]
    order = df.sort_values("ref_chars").index.tolist()
    rng = np.random.default_rng(0)
    split = {}
    for k in range(0, len(order), 2):
        pair = order[k:k + 2]
        rng.shuffle(pair)
        split[pair[0]] = "train"
        if len(pair) > 1:
            split[pair[1]] = "test"
    df["split"] = df.index.map(split)
    df["parents"] = df.rubric.map(lambda r: [i["parent_idx"] for i in r])
    df["levels"] = df.rubric.map(lambda r: [i["level"] for i in r])
    df["statements"] = df.rubric.map(lambda r: [i["text"] for i in r])
    f = out / "dataset.parquet"
    df.to_parquet(f)
    print(len(df), df.split.value_counts().to_dict(), "items/seed", df.statements.map(len).mean())
    return f
