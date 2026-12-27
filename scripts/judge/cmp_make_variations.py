"""Idea 2 data: Qwen4-35B-A3B (Q4) rewrites a reference SVG so that chosen rubric items become false.
usage: cmp_make_variations.py <split> <n_samples> [workers]   -> data/judge_cmp/var/<split>.jsonl (resumable)"""
import sys, json, concurrent.futures as cf, threading, random
from pathlib import Path
import numpy as np
from PIL import Image
import io
from svg_drawer.judge.compare.common import *
from svg_drawer.common.seeds.render import render_png

split, N = sys.argv[1], int(sys.argv[2]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 3
PROMPT = """Below is an SVG drawing and the list of rubric statements it satisfies (hierarchical: level 1 = overall, level 2 = object, level 3 = detail; "parent" is the statement a detail belongs to).

Create {k} NEGATIVE VARIATIONS of the SVG. Each variation must make exactly ONE chosen statement FALSE (pick a different statement, level 2 or 3, for each variation) while keeping the rest of the drawing as unchanged as possible. Typical edits: change a colour (to a clearly different hue), delete or shift an element, change a count, move/resize/rotate an object, change a shape, remove an outline. The change must be visually obvious, not subtle.

Each variation is a list of edits; each edit is an exact substring `find` copied from the SVG (it must occur in the SVG) and its replacement `replace`. Keep edits short (a few attributes or one element). To delete an element, replace the whole element tag with an empty string.

SVG:
{svg}

Statements:
{stmts}

Answer with JSON only: [{{"target": <statement index>, "edits": [{{"find": "...", "replace": "..."}}], "what": "<short description of the change>"}}, ...]"""

out = CMP / "var" / f"{split}.jsonl"; out.parent.mkdir(parents=True, exist_ok=True)
done = {json.loads(l)["seed_id"] for l in out.open()} if out.exists() else set()
S = load_samples(split).sample(frac=1, random_state=0).head(N)
S = S[~S.seed_id.isin(done) & (S.svg.str.len() <= VAR_MAX_CHARS)]; lock = threading.Lock()

def apply(svg, edits):
    for e in edits:
        f, r = e.get("find", ""), e.get("replace", "")
        if not f or f not in svg: return None
        svg = svg.replace(f, r, 1 if len(f) > 12 else 1000)
    return svg

def diff(a, b):
    A = np.asarray(Image.open(io.BytesIO(a)).convert("RGB"), dtype=np.int16); B = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.int16)
    return float((np.abs(A - B).sum(-1) > 40).mean())

def work(r):
    its = items(r); stmts = "\n".join(f'{i["idx"]}. [level {i["level"]}, parent {i["parent"]}] {i["text"]}' for i in its)
    try:
        t = qwen4([{"role": "user", "content": PROMPT.format(k=3, svg=r.svg, stmts=stmts)}], max_tokens=1500)
        v = parse_json(t) or []
    except Exception as e:
        return {"seed_id": r.seed_id, "error": str(e), "variations": []}
    ref = render_png(r.svg); res = []
    for x in v if isinstance(v, list) else []:
        try:
            tg = int(x["target"]); svg2 = apply(r.svg, x["edits"]); assert svg2 and 0 <= tg < len(its) and its[tg]["level"] >= 2
            png = render_png(svg2); assert png; d = diff(ref, png)
            res.append({"target": tg, "what": x.get("what", ""), "svg": svg2, "pixdiff": d, "ok": 0.002 <= d <= 0.6})
        except Exception:
            continue
    return {"seed_id": r.seed_id, "variations": res, "raw": t[:3000]}

with cf.ThreadPoolExecutor(W) as ex:
    for k, o in enumerate(ex.map(work, S.itertuples())):
        with lock, out.open("a") as f: f.write(json.dumps(o) + "\n")
        print(k, o["seed_id"], len(o["variations"]), sum(v["ok"] for v in o["variations"]), flush=True)
