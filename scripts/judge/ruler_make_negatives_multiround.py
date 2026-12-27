"""Multi-round LLM edits for a rubric item (default item 3, strong). Loop per reference SVG, at most --rounds rounds:
  edit   : DeepSeek rewrites the SVG (round 1: single-shot prompt of ruler_make_negatives_llm.py; later rounds: previous edit + critic advice)
  render : the edit is rendered; a render failure or a near-identical image (mean pixel diff < 0.3%) is reported back without calling the critic
  critic : DeepSeek (vision) sees original and edit and answers in JSON: band of the item for the edit, visible_change, subject_recognizable, others_unchanged, advice
  accept : band <= 0.35 and the three booleans true; otherwise advice goes into the next round
The 8B teacher is NOT used in the loop (it would select negatives for what the 8B already detects); it only scores the result afterwards (stage score).
usage: ruler_make_negatives_multiround.py <run|score|report> [--item 3] [--rounds 3] [--n-icon 10] [--n-illu 10]"""
import sys, os, json, base64, argparse, time, concurrent.futures as cf
from pathlib import Path
import numpy as np, requests
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
import ruler_make_negatives_llm as base
from svg_drawer.common.seeds.render import render_png
OUT = ROOT / "data/ruler/llm_negatives_mr"; OUT.mkdir(parents=True, exist_ok=True)

CRITIC = """You verify a controlled edit made to an SVG drawing. Image A is the original render, image B is the edited render.
Drawing instruction: "{q}"
Target rubric item: {title}
Description: {description}
Scoring guide: {guide}

The edit should make ONLY this item fall to the 0.1-0.3 band for B, while the subject stays recognisable and the other aspects (colours, drawing style, placement, scale, all required parts, rendering cleanliness) are unchanged from A.
Answer in JSON only: {{"band": <your 0-1 score of B on the target item>, "visible_change": <true if B visibly differs from A in the aspect this item measures>, "subject_recognizable": <true/false>, "others_unchanged": <true if nothing else (colour, style, placement, scale, parts) changed>, "advice": "<one or two sentences: what to change in the SVG so that the target item clearly fails and nothing else changes>"}}"""
REVISE = """You are refining a controlled counterfactual edit of an SVG drawing for an image judge test.

Drawing instruction: "{q}"
TARGET ITEM {k}: {title}
Description: {description}
Scoring guide: {guide}
Goal: the edited drawing should fall in the 0.1-0.3 band on this item only. {hint}
Keep unchanged: the subject and all its required parts (recognisable), colours, drawing style, placement and scale.

ORIGINAL SVG:
{orig}

YOUR PREVIOUS EDIT (round {r}):
{prev}

A reviewer who looked at the renders reports: {problem}
Reviewer advice: {advice}

Write a new complete SVG that fixes this. It must remain a degraded version of the ORIGINAL (start from the original or from your previous edit, whichever is easier), with the same viewBox and valid, closed tags.
Return JSON only: {{"change": "one sentence naming what you changed", "svg": "<the complete SVG source>"}}"""

def b64(png): return "data:image/png;base64," + base64.b64encode(png).decode()
def call(content, tries=3):
    body = {"model": base.MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 8000, "temperature": 0, "reasoning": {"effort": "none", "exclude": True}, "response_format": {"type": "json_object"}}
    for a in range(tries):
        r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]}, json=body, timeout=300)
        if r.status_code == 200 and r.json().get("choices"):
            j = r.json(); u = j.get("usage", {}); TOK[0] += u.get("prompt_tokens", 0); TOK[1] += u.get("completion_tokens", 0)
            try: return json.loads(j["choices"][0]["message"]["content"])
            except Exception: return None
        time.sleep(3 * (a + 1))
TOK = [0, 0]

def trajectory(r, g, k, rounds):
    it = r["items"][k]; orig = g[r["id"]]; po = render_png(orig, 512); hist = []; prev = None; problem = advice = ""
    for rd in range(1, rounds + 1):
        if rd == 1:
            o = call(base.PROMPT.format(q=r["instruction"], band=base.BANDS["strong"], k=k + 1, title=it["title"], description=it["description"], guide=it["guide"],
                                         others="\n".join(f"- {x['title']}: {x['description']}" for i, x in enumerate(r["items"]) if i != k), hint=base.HINT[k], strength="strong", svg=orig))
        else:
            o = call(REVISE.format(q=r["instruction"], k=k + 1, title=it["title"], description=it["description"], guide=it["guide"], hint=base.HINT[k], orig=orig, r=rd - 1, prev=prev, problem=problem, advice=advice))
        svg = (o or {}).get("svg"); step = {"round": rd, "change": (o or {}).get("change"), "svg": svg}
        if not svg: step["verdict"] = "no svg returned"; hist.append(step); problem, advice = "no valid JSON/SVG came back", "return valid JSON with the full SVG"; continue
        pe = render_png(svg, 512)
        if not pe: step["verdict"] = "render failed"; hist.append(step); prev = svg; problem, advice = "the SVG did not render (invalid markup)", "fix the markup"; continue
        from PIL import Image; import io
        diff = float(np.abs(np.asarray(Image.open(io.BytesIO(po)).convert("L"), float) - np.asarray(Image.open(io.BytesIO(pe)).convert("L"), float)).mean() / 255); step["diff"] = diff; prev = svg
        if diff < 0.003: step["verdict"] = "no visible change"; hist.append(step); problem, advice = "the render is identical to the original (no visible change)", "make a much larger, clearly visible change to the shapes' geometry"; continue
        c = call([{"type": "text", "text": "Image A (original):"}, {"type": "image_url", "image_url": {"url": b64(po)}}, {"type": "text", "text": "Image B (edited):"}, {"type": "image_url", "image_url": {"url": b64(pe)}},
                  {"type": "text", "text": CRITIC.format(q=r["instruction"], title=it["title"], description=it["description"], guide=it["guide"])}]) or {}
        step["critic"] = c; ok = bool(c.get("visible_change")) and bool(c.get("subject_recognizable")) and bool(c.get("others_unchanged")) and float(c.get("band", 1)) <= 0.35
        step["verdict"] = "accepted" if ok else "revise"; hist.append(step)
        if ok: break
        bad = [n for n, v in (("the edit is not visibly degrading this item", c.get("visible_change")), ("the subject is no longer recognisable", c.get("subject_recognizable")), ("other aspects changed", c.get("others_unchanged"))) if not v]
        if float(c.get("band", 1)) > 0.35: bad.append(f"the item still scores about {c.get('band')} (needs 0.1-0.3)")
        problem, advice = "; ".join(bad) or "unclear", c.get("advice", "")
    return hist

def run(a):
    P, g = base.pick(a); k = a.item - 1; f = OUT / f"trajectories_i{a.item}.jsonl"; done = {json.loads(l)["pid"] for l in f.open()} if f.exists() else set(); todo = [r for r in P if r["id"] not in done]
    print("prompts todo", len(todo), flush=True)
    with cf.ThreadPoolExecutor(8) as ex, f.open("a") as fh:
        for r, h in zip(todo, ex.map(lambda r: trajectory(r, g, k, a.rounds), todo)):
            fh.write(json.dumps({"pid": r["id"], "item": k, "hist": h}) + "\n"); fh.flush()
    print("tokens in/out", TOK, "approx cost $%.3f" % (TOK[0] * 0.15e-6 + TOK[1] * 0.6e-6))

def score(a):
    import importlib.util
    spec = importlib.util.spec_from_file_location("pi", ROOT / "scripts/judge/ruler_peritem.py"); pi = importlib.util.module_from_spec(spec); sys.argv = ["x", "none"]; spec.loader.exec_module(pi)
    P, g = base.pick(a); byid = {r["id"]: r for r in P}; T = [json.loads(l) for l in open(OUT / f"trajectories_i{a.item}.jsonl")]; (OUT / "png").mkdir(exist_ok=True); jobs = []
    for t in T:
        jobs.append((f"{t['pid']}|orig", g[t["pid"]], byid[t["pid"]]))
        for s in t["hist"]:
            if s.get("svg") and s.get("verdict") not in ("render failed", "no svg returned"): jobs.append((f"{t['pid']}|r{s['round']}", s["svg"], byid[t["pid"]]))
    def one(x):
        key, svg, r = x; png = render_png(svg, 1000)
        if not png: return key, None
        (OUT / "png" / (key.replace("|", "_") + ".png")).write_bytes(png); return key, [pi.ask(png, r["instruction"], it) for it in r["items"]]
    with cf.ThreadPoolExecutor(4) as ex: res = dict(ex.map(one, jobs))
    json.dump(res, open(OUT / f"scores_i{a.item}.json", "w")); print("scored", len(res))

def report(a):
    T = [json.loads(l) for l in open(OUT / f"trajectories_i{a.item}.jsonl")]; S = json.load(open(OUT / f"scores_i{a.item}.json")); k = a.item - 1
    acc = [t for t in T if any(s.get("verdict") == "accepted" for s in t["hist"])]; rounds = [next(s["round"] for s in t["hist"] if s.get("verdict") == "accepted") for t in acc]
    print(f"prompts {len(T)}; accepted by the critic {len(acc)} ({len(acc) / len(T):.0%}); accepted at round: " + str({r: rounds.count(r) for r in sorted(set(rounds))}))
    fin = []
    for t in T:
        s = next((s for s in t["hist"] if s.get("verdict") == "accepted"), None) or ([x for x in t["hist"] if x.get("svg") and S.get(f"{t['pid']}|r{x['round']}")] or [None])[-1]
        if s and S.get(f"{t['pid']}|r{s['round']}"): fin.append((t["pid"], s, S[f"{t['pid']}|r{s['round']}"], S[f"{t['pid']}|orig"]))
    tp = np.array([f[2][k] for f in fin]); subj = np.array([min(f[2][0], f[2][1]) for f in fin]); print(f"final edits scored by the 8B: {len(fin)}; item {a.item} p(yes) orig {np.mean([f[3][k] for f in fin]):.2f} -> edit {tp.mean():.2f}; below 0.5: {np.mean(tp < .5):.0%}; subject kept (items 1,2 >= .5): {np.mean(subj >= .5):.0%}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--item", type=int, default=3); ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n-icon", type=int, default=10); ap.add_argument("--n-illu", type=int, default=10); ap.add_argument("--max-chars", type=int, default=6000); a = ap.parse_args()
    {"run": run, "score": score, "report": report}[a.stage](a)
