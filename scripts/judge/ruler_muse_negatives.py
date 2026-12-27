"""Negatives built with the SVG harness by an OpenRouter model, which also judges whether the targeted rubric criterion is invalidated.
100 held-out drawings (data/ruler/full/drawings.jsonl, split=test), 3 criteria per drawing, balanced over the six.
Judge: one call per image grades all six criteria; original and edited are judged separately (the judge never sees both).
usage: ruler_muse_negatives.py build|judge [--limit N]   (resumable; output in data/ruler/harness_muse/)"""
import sys, os, json, base64, argparse, time, random, threading, concurrent.futures as cf
from pathlib import Path
import requests
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
import ruler_harness_build as hb
from svg_drawer.common.seeds.render import render_png

MODEL = "meta/muse-ember-1.1:free"
OUT = ROOT / "data/ruler/harness_muse"
lock = threading.Lock(); next_slot = [0.0]; daily_stop = threading.Event(); USED = [0]

class ApiError(Exception): pass

def ask(content, tries=5):
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 12000, "temperature": 0, "reasoning": {"effort": "low"}}
    last = ""
    for a in range(tries):
        if daily_stop.is_set(): raise ApiError("daily limit reached")
        with lock:   # free models: 20 requests per minute
            wait = max(0.0, next_slot[0] - time.time()); next_slot[0] = time.time() + wait + 3.3
        time.sleep(wait)
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]}, json=body, timeout=600)
            USED[0] += 1; j = r.json()
            if "per-day" in json.dumps(j.get("error", "")): daily_stop.set(); raise ApiError("daily limit reached")
            txt = j["choices"][0]["message"]["content"]; return json.loads(txt[txt.index("{"): txt.rindex("}") + 1])
        except ApiError: raise
        except Exception as e: last = str(e)[:200]
        time.sleep(5 * (a + 1))
    raise ApiError(last)

def drawings(limit):
    R = [json.loads(l) for l in open(ROOT / "data/ruler/full/drawings.jsonl")]; R = [r for r in R if r["split"] == "test"]
    return R[:limit] if limit else R

def assign(R):
    """3 distinct criteria per drawing, keeping counts balanced; criterion 2 (remove a component) needs at least two elements."""
    rng = random.Random(0); count = {k: 0 for k in range(1, 7)}; out = {}
    for r in R:
        ok = [k for k in count if k != 2 or len(hb.Doc.parse(r["svg"]).elems) >= 2]; rng.shuffle(ok)
        out[r["id"]] = sorted(sorted(ok, key=count.get)[:3])
        for k in out[r["id"]]: count[k] += 1
    return out

def read(f): return [json.loads(l) for l in open(f)] if f.exists() else []

def pool(jobs, fn, f, workers=6):
    t0 = time.time(); n = fail = 0
    with cf.ThreadPoolExecutor(workers) as ex, f.open("a") as fh:
        for fut in cf.as_completed([ex.submit(fn, j) for j in jobs]):
            try: fh.write(json.dumps(fut.result()) + "\n"); fh.flush(); n += 1
            except Exception as e: fail += 1; print("  failed:", str(e)[:150], flush=True)
            if (n + fail) % 20 == 0: print(f"  {n}/{len(jobs)} done, {fail} failed, {USED[0]} requests, {time.time() - t0:.0f}s", flush=True)
    print(f"finished: {n} done, {fail} failed, {USED[0]} requests, {time.time() - t0:.0f}s", flush=True)

def build(R):
    f = OUT / "episodes.jsonl"; done = {(e["pid"], e["item"]) for e in read(f)}; A = assign(drawings(0)); g = {r["id"]: r["svg"] for r in R}
    hb.call = ask; hb.BUILDER = "muse"   # API errors propagate, so a failed call is retried on the next run instead of being recorded as a rejected edit
    jobs = [(r, k) for r in R for k in A[r["id"]] if (r["id"], k) not in done]; print("build todo", len(jobs), flush=True)
    pool(jobs, lambda j: hb.episode(j[0], g, j[1], 6), f)

JUDGE = """You are grading one SVG drawing (the image above) against a rubric.

Drawing instruction: "{q}"

Rubric:
{rubric}

For EACH of the six criteria decide whether the drawing satisfies it. "score" is your grade from 0 to 1 on the criterion's scoring guide; "pass" is true only if the criterion is satisfied.
Judge each criterion on its own: a flaw that belongs to one criterion should not lower the others.
Answer with one JSON object only: {{"items": [{{"k": 1, "score": 0.0, "pass": false}}, ... one entry per criterion, k from 1 to 6]}}"""

def judge(R):
    f = OUT / "judge.jsonl"; done = {(x["pid"], x["item"]) for x in read(f)}; byid = {r["id"]: r for r in R}; png = OUT / "png"; png.mkdir(exist_ok=True)
    E = [e for e in read(OUT / "episodes.jsonl") if e["accepted"] and e["pid"] in byid]
    keys = [(p, 0) for p in dict.fromkeys(e["pid"] for e in E)] + [(e["pid"], e["item"]) for e in E]   # item 0 = the original
    svg = {(e["pid"], e["item"]): e["svg"] for e in E}
    def one(key):
        pid, item = key; r = byid[pid]; path = png / f"{pid}_i{item}.png"
        if not path.exists(): path.write_bytes(render_png(svg[key] if item else r["svg"], 1000))
        rubric = "\n".join(f"{k}. {it['title']}\n   {it['description']}\n   Scoring guide: {it['guide']}" for k, it in enumerate(r["items"], 1))
        a = ask([hb.b64(path.read_bytes()), {"type": "text", "text": JUDGE.format(q=r["instruction"], rubric=rubric)}])
        v = {int(x["k"]): [float(x["score"]), bool(x["pass"])] for x in a["items"]}
        return {"pid": pid, "item": item, "score": [v[k][0] for k in range(1, 7)], "pass": [v[k][1] for k in range(1, 7)]}
    jobs = [k for k in keys if k not in done]; print("judge todo", len(jobs), flush=True)
    pool(jobs, one, f)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["build", "judge"]); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); {"build": build, "judge": judge}[a.stage](drawings(a.limit))
