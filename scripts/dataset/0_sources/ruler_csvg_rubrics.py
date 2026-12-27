"""ColorSVG-100K -> paper-style tasks. Takes a random fraction of the ColorSVG TRAIN file, keeps usable SVGs (same filter as ruler_series_extra10k.py),
and has Qwen3.8-27B (llama.cpp :8098, looks at the rendered picture + category) write an instruction and the concept-readability item in the paper's format.
Only item 1 (concept readability) is written: it is the only item the judge is trained on.
Output data/ruler/csvg/drawings.jsonl, one row per drawing like paper_train rows + svg + split "train" (resumable; failures are listed in failed.jsonl).
usage: ruler_csvg_rubrics.py [--frac 0.5] [--limit N] [--par 12] [--seed 0]"""
import argparse, base64, concurrent.futures as cf, json, random, re, sys, time
from pathlib import Path
import requests
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src")); sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
from svg_drawer.generative_svg.rl.svg_harness import Doc
from svg_drawer.common.seeds.render import render_png
OUT = ROOT / "data/ruler/csvg"; OUT.mkdir(parents=True, exist_ok=True)

def usable(s):
    try:
        doc = Doc.parse(s); return set(re.findall(r"<([a-zA-Z]+)", s)) <= {"svg", "path"} and 1 <= len(doc.elems) <= 120 and len(s) <= 20000 and doc.render(64) is not None
    except Exception: return False

def examples():
    R = [json.loads(l) for l in open(ROOT / "data/ruler/paper_train.jsonl")]; rng = random.Random(5); ex = rng.sample([r for r in R if r["source"] == "icon"], 2) + rng.sample([r for r in R if r["source"] != "icon"], 1)
    return [{"instruction": r["instruction"], **{k: r["items"][0][k] for k in ("title", "description", "guide")}} for r in ex]
EX = examples()

PROMPT = ("You write tasks for an SVG drawing benchmark. Examples of the expected format:\n" + "\n".join(json.dumps(e) for e in EX) +
          "\n\nThe attached picture is a reference drawing (dataset category: \"{cat}\"). Write the task that this drawing would be the ideal answer to. "
          "The instruction is one or two sentences describing what to draw, in the same style as the examples, with the concrete visual details visible in the picture "
          "(main subject, colours, layout); do not mention that it is a reference or that you see a picture. "
          "The other fields are the concept readability criterion for that exact instruction, in the same style as the examples (title ends with 'Concept Readability'; "
          "the guide gives the bands 0.9-1.0, 0.7-0.8, 0.4-0.6, 0.1-0.3, 0.0). Answer with JSON only: {\"instruction\": ..., \"title\": ..., \"description\": ..., \"guide\": ...}")

def ask(png, cat, seed):
    body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
                                                        {"type": "text", "text": PROMPT.replace("{cat}", cat)}]}],
            "temperature": 0.6, "seed": seed, "max_tokens": 600, "chat_template_kwargs": {"enable_thinking": False}}
    for _ in range(3):
        try:
            t = requests.post("http://127.0.0.1:8098/v1/chat/completions", json=body, timeout=900).json()["choices"][0]["message"]["content"]
            j = json.loads(re.search(r"\{.*\}", t, re.S).group(0))
            if all(isinstance(j.get(k), str) and j[k].strip() for k in ("instruction", "title", "description", "guide")) and "0.0" in j["guide"] and "0.9-1.0" in j["guide"]: return j
        except Exception: pass
        body["seed"] += 100003
    return None

def one(i, r):
    png = render_png(r["svg"], 512); j = ask(png, r["category"], i)
    if j is None: return {"fail": i}
    ins = j["instruction"].strip()
    return {"id": f"csvg_{i:05d}", "source": "colorsvg", "category": r["category"], "instruction": ins,
            "user_prompt": f"Generate an SVG illustration for the following description:\n\n{ins}\n\nOutput only SVG code.",
            "items": [{"title": j["title"].strip(), "description": j["description"].strip(), "guide": j["guide"].strip(), "weight": 5.0}], "split": "train", "svg": r["svg"]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--frac", type=float, default=.5); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--par", type=int, default=12); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    D = json.load(open(ROOT / "ColorSVG-100K/train.json")); idx = list(range(len(D))); random.Random(a.seed).shuffle(idx); idx = idx[: int(len(D) * a.frac)]
    f = OUT / "drawings.jsonl"; ff = OUT / "failed.jsonl"; done = set()
    for p in (f, ff):
        if p.exists(): done |= {json.loads(l).get("id") or f"csvg_{json.loads(l)['fail']:05d}" for l in open(p)}
    jobs = [i for i in idx if f"csvg_{i:05d}" not in done][: a.limit or None]; print("todo", len(jobs), "of", len(idx), flush=True); t0 = time.time(); n = ok = 0; skipped = 0
    def go(i):
        if not usable(D[i]["svg"]): return {"skip": i}
        try: return one(i, D[i])
        except Exception as e: return {"fail": i, "err": repr(e)[:100]}
    with cf.ThreadPoolExecutor(a.par) as ex, f.open("a") as fh, ff.open("a") as fe:
        for rec in ex.map(go, jobs):
            n += 1
            if "skip" in rec: skipped += 1; fe.write(json.dumps({"fail": rec["skip"], "why": "unusable"}) + "\n")
            elif "fail" in rec: fe.write(json.dumps(rec) + "\n")
            else: fh.write(json.dumps(rec) + "\n"); ok += 1
            if n % 200 == 0: fh.flush(); fe.flush(); print(f"{n}/{len(jobs)} ok {ok} unusable {skipped} {time.time() - t0:.0f}s", flush=True)
    print(f"done ok {ok} unusable {skipped} in {time.time() - t0:.0f}s", flush=True)
