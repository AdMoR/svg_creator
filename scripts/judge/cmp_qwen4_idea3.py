"""Idea 3 + direct baseline with Qwen4-35B-A3B (Q4, llama-server :8099). Resumable jsonl caches in data/judge_cmp/qwen4/.
 describe : (image + SVG code) -> precise hierarchical description (JSON tree of level 1/2/3 items)
 match    : text only: rubric items vs. the description -> yes / partial / no per item           [idea 3]
 direct   : image + rubric (no code, no description) -> yes / no per item                       [strong zero-shot reference]
usage: cmp_qwen4_idea3.py <describe|match|direct> <split> [workers]"""
import sys, json, threading, concurrent.futures as cf
import pandas as pd
from svg_drawer.judge.compare.common import *

stage, split = sys.argv[1], sys.argv[2]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 2
Q = CMP / "qwen4"; Q.mkdir(exist_ok=True)
I = pd.read_parquet(CMP / f"images_{split}.parquet"); L = pd.read_parquet(CMP / f"labels_{split}.parquet")
S = load_samples().set_index("seed_id")
# images that Qwen4 judges grade: the reference, the first variation, and the foreign drawing (re-uses another sample's description)
Q4 = set(q4_set()) if split == "test" else set(I.seed_id)
graded = I[I.seed_id.isin(Q4) & ((I.kind == "ref") | (I.kind == "foreign") | I.image_id.str.endswith("_var0"))]

DESC = """You are given an image rendered from an SVG file, and the SVG code. Describe the drawing precisely and objectively as a HIERARCHICAL list:
- level 1 (2-4 items): overall composition, background, style (flat/outline/gradient...), palette;
- level 2: each distinct object or part: what it is, how many, where it is (use relative positions), main colour;
- level 3: specific details of ONE level-2 object (parent): colours of sub-parts, shapes, outlines, relative placement, counts.
Only state what is really visible in the image / present in the code. Be concrete (counts, colour names, positions). At most 25 items.
SVG code:
{svg}

Answer with JSON only: [{{"id": "1", "level": 1, "parent": "", "text": "..."}}, {{"id": "2", "level": 2, "parent": "1", "text": "..."}}, ...]"""
MATCH = """Below is a precise hierarchical DESCRIPTION of a drawing and a list of RUBRIC statements. Using ONLY the description (you cannot see the drawing), decide for each rubric statement whether the description shows it to be true.
- "yes": the description clearly establishes the statement;
- "partial": it is partly established or the description is vague about it;
- "no": the description contradicts the statement, or does not mention what it requires.

DESCRIPTION:
{desc}

RUBRIC:
{rubric}

Answer with JSON only: [{{"idx": <rubric number>, "verdict": "yes"|"partial"|"no"}}, ...] with one entry for each of the {n} rubric statements."""
DIRECT = """Look at the image (a drawing rendered from an SVG). For each rubric statement below, answer whether it is true of the image. The statements are hierarchical (indented): a detail is only true if the object it belongs to is present.

RUBRIC:
{rubric}

Answer with JSON only: [{{"idx": <number>, "verdict": "yes"|"no"}}, ...] with one entry for each of the {n} statements."""

def rub(r): return "\n".join(f"{'  ' * (int(l) - 1)}{i}. {s}" for i, (s, l) in enumerate(zip(r.statements, r.levels)))
def dtxt(items): return "\n".join(f"{'  ' * (int(i.get('level', 1)) - 1)}- [{i.get('id')}] {i.get('text')}" for i in items)
def load(f): return {json.loads(l)["key"]: json.loads(l) for l in f.open()} if f.exists() else {}
lock = threading.Lock()

def run(jobs, fn, out):
    done = load(out); jobs = [j for j in jobs if j[0] not in done]; print(stage, "todo", len(jobs), flush=True)
    def w(j):
        try: o = fn(j)
        except Exception as e: o = {"error": str(e)}
        o["key"] = j[0]
        with lock, out.open("a") as f: f.write(json.dumps(o) + "\n")
        print(j[0], "err" if "error" in o else "ok", flush=True)
    with cf.ThreadPoolExecutor(W) as ex: list(ex.map(w, jobs))

if stage == "describe":
    D = graded[graded.kind != "foreign"]
    def fn(j):
        r = D[D.image_id == j[0]].iloc[0]; t = qwen4([{"role": "user", "content": [img_part(open(r.png, "rb").read()), {"type": "text", "text": DESC.format(svg=r.svg if len(r.svg) <= 14000 else '(omitted: too long, rely on the image)')}]}], max_tokens=1800)
        return {"desc": parse_json(t), "raw": t[:4000]}
    run([(i,) for i in D.image_id], fn, Q / f"desc_{split}.jsonl")
elif stage == "match":
    desc = load(Q / f"desc_{split}.jsonl")
    def fn(j):
        iid, = j; r = graded[graded.image_id == iid].iloc[0]
        dkey = f"{r.src_seed}_ref" if r.kind == "foreign" else iid   # foreign image = reference drawing of src_seed
        d = desc[dkey]["desc"]; row = S.loc[r.seed_id]
        t = qwen4([{"role": "user", "content": MATCH.format(desc=dtxt(d), rubric=rub(row), n=len(row.statements))}], max_tokens=900)
        return {"verdicts": parse_json(t), "raw": t[:2000]}
    ok = [i for i in graded.image_id if (f"{graded[graded.image_id == i].iloc[0].src_seed}_ref" if graded[graded.image_id == i].iloc[0].kind == "foreign" else i) in desc and desc[(f"{graded[graded.image_id == i].iloc[0].src_seed}_ref" if graded[graded.image_id == i].iloc[0].kind == "foreign" else i)].get("desc")]
    run([(i,) for i in ok], fn, Q / f"match_{split}.jsonl")
elif stage == "direct":
    def fn(j):
        r = graded[graded.image_id == j[0]].iloc[0]; row = S.loc[r.seed_id]
        t = qwen4([{"role": "user", "content": [img_part(open(r.png, "rb").read()), {"type": "text", "text": DIRECT.format(rubric=rub(row), n=len(row.statements))}]}], max_tokens=700)
        return {"verdicts": parse_json(t), "raw": t[:2000]}
    run([(i,) for i in graded.image_id], fn, Q / f"direct_{split}.jsonl")
