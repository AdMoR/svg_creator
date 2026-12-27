"""DeepSeek drives the SVG harness (src/svg_drawer/generative_svg/rl/svg_harness.py) to build a negative for one rubric item (3 = silhouette, 4 = composition, strong band).
The model never writes SVG: each turn it returns one JSON action (apply an operator with parameters on chosen elements / undo); the harness applies it deterministically,
measures the effect against the original and returns the numbers and the render. Accepted as soon as the item's measured rule is met (no judge in the loop).
stages: run (DeepSeek, OPENROUTER_API_KEY) | score (8B server on :8099) | report
usage: ruler_harness_negatives.py <run|score|report> [--items 3 4] [--turns 8] [--n-icon 10] [--n-illu 10]"""
import sys, os, json, base64, argparse, time, concurrent.futures as cf
from pathlib import Path
import numpy as np, requests
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
import ruler_make_negatives_llm as base
from svg_drawer.generative_svg.rl.svg_harness import Doc, diagnostics, RULES, OPS
OUT = ROOT / "data/ruler/harness_negatives"; OUT.mkdir(parents=True, exist_ok=True)
TOK = [0, 0]
TOOLS = {"jitter": 'jitter  params {"amp": 0.01-0.06}  random wobble on every coordinate of the chosen elements (fraction of the canvas; 0.01 subtle, 0.03 clear, 0.06 heavy)',
         "polygonize": 'polygonize  params {"prob": 0-1}  replaces that share of curve/arc segments of the chosen elements by straight lines (crude, faceted outline)',
         "quantize": 'quantize  params {"grid": 0.02-0.12}  snaps coordinates of the chosen elements to a coarse grid (jagged, blocky contours)',
         "stretch": 'stretch  params {"sx": 0.5-1.8, "sy": 0.5-1.8}  squashes/stretches each chosen element about its own centre (distorted proportions)',
         "scale_all": 'scale_all  params {"s": 0.1-1.5}  scales the whole drawing about the canvas centre (ids ignored)',
         "shift_all": 'shift_all  params {"dx": -0.8..0.8, "dy": -0.8..0.8}  moves the whole drawing, as fractions of the canvas (ids ignored)'}
THRESH = {3: "0.25 <= change_rel <= 1.5 AND 0.8 <= bbox_ratio <= 1.25 AND 0.7 <= ink_ratio <= 1.4",
          4: "(bbox_ratio <= 0.3 OR center_shift >= 0.3 OR ink_ratio <= 0.55) AND ink_ratio >= 0.04"}
PROMPT = """You are building a controlled counterfactual test image for an SVG image judge. You cannot write SVG; you edit the drawing with a small toolbox and a measuring harness.

Drawing instruction: "{q}"
TARGET RUBRIC ITEM {k}: {title}
Description: {description}
Scoring guide: {guide}
Goal: edit the drawing until this item would fall in the 0.1-0.3 band, changing only what this item measures. Concretely the harness accepts the edit as soon as, measured on the render against the original: {thresh}
(change_rel = changed pixels / the original drawing's ink area; bbox_ratio = size of the ink bounding box vs the original; ink_ratio = ink area vs the original; center_shift = move of the ink box centre, fraction of the canvas.)

TOOLBOX (each apply works on the current state; ids = element ids to edit, [] means all):
{tools}

ELEMENTS (bbox_pct = x0,y0,x1,y1 in % of the canvas; ink_share = share of the drawing's ink):
{table}

HISTORY (oldest first):
{history}

CURRENT MEASUREMENT vs original: {metrics}

Two images follow: the ORIGINAL render, then the CURRENT render.
Answer with ONE JSON object only: {{"action": "apply", "op": "<operator>", "ids": [..], "params": {{..}}, "why": "<short>"}} or {{"action": "undo"}}. Prefer the few elements with the largest ink_share; increase the strength if the measured effect is too small, decrease it if the drawing is destroyed."""

def b64(png): return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}

def call(content):
    body = {"model": base.MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 600, "temperature": 0, "reasoning": {"effort": "none", "exclude": True}, "response_format": {"type": "json_object"}}
    for a in range(3):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]}, json=body, timeout=300)
            if r.status_code == 200 and r.json().get("choices"):
                j = r.json(); TOK[0] += j.get("usage", {}).get("prompt_tokens", 0); TOK[1] += j.get("usage", {}).get("completion_tokens", 0)
                return json.loads(j["choices"][0]["message"]["content"])
        except Exception: pass
        time.sleep(3 * (a + 1))

def episode(r, g, k, turns):
    item = k + 1; orig = Doc.parse(g[r["id"]]); stack = [orig]; hist = []; it = r["items"][k]; table = json.dumps(orig.table()); po = orig.render(384)
    tools = "\n".join("- " + TOOLS[o] for o in OPS[item]); ok_fn = RULES[item][1]; rec = {"pid": r["id"], "item": item, "turns": [], "accepted": False}
    for t in range(1, turns + 1):
        cur = stack[-1]; m = diagnostics(orig, cur) if len(stack) > 1 else {"change_rel": 0, "ink_ratio": 1, "bbox_ratio": 1, "center_shift": 0}
        p = PROMPT.format(q=r["instruction"], k=item, title=it["title"], description=it["description"], guide=it["guide"], thresh=THRESH[item], tools=tools, table=table,
                          history="\n".join(hist) or "(nothing yet)", metrics=json.dumps(m))
        a = call([{"type": "text", "text": p}, b64(po), b64(cur.render(384))])
        step = {"turn": t, "action": a}
        if not isinstance(a, dict) or a.get("action") not in ("apply", "undo"): step["error"] = "bad action"; rec["turns"].append(step); hist.append(f"turn {t}: invalid answer, use the JSON format"); continue
        if a["action"] == "undo":
            if len(stack) > 1: stack.pop()
            hist.append(f"turn {t}: undo"); rec["turns"].append(step); continue
        op = a.get("op")
        if op not in OPS[item]: step["error"] = f"operator {op} not allowed"; rec["turns"].append(step); hist.append(f"turn {t}: operator {op} is not available for this item"); continue
        try: new = stack[-1].apply(op, [int(i) for i in a.get("ids", [])], a.get("params", {}) or {}, seed=t)
        except Exception as e: step["error"] = str(e)[:100]; rec["turns"].append(step); hist.append(f"turn {t}: error {str(e)[:80]}"); continue
        stack.append(new); m = diagnostics(orig, new); step["metrics"] = m
        hist.append(f"turn {t}: {op} ids={a.get('ids')} params={a.get('params')} -> {json.dumps(m)}"); rec["turns"].append(step)
        if m.get("error"): stack.pop(); continue
        if ok_fn(m): rec["accepted"] = True; break
    rec["svg"] = stack[-1].svg(); rec["final_metrics"] = diagnostics(orig, stack[-1]) if len(stack) > 1 else None; rec["n_turns"] = len(rec["turns"]); return rec

def run(a):
    P, g = base.pick(a); f = OUT / "episodes.jsonl"; done = {(json.loads(l)["pid"], json.loads(l)["item"]) for l in f.open()} if f.exists() else set()
    jobs = [(r, it - 1) for it in a.items for r in P if (r["id"], it) not in done]; print("episodes todo", len(jobs), flush=True)
    with cf.ThreadPoolExecutor(6) as ex, f.open("a") as fh:
        for rec in ex.map(lambda j: episode(j[0], g, j[1], a.turns), jobs): fh.write(json.dumps(rec) + "\n"); fh.flush()
    print("tokens in/out", TOK, "approx cost $%.3f" % (TOK[0] * 0.15e-6 + TOK[1] * 0.6e-6))

def score(a):
    import importlib.util
    from svg_drawer.common.seeds.render import render_png
    spec = importlib.util.spec_from_file_location("pi", ROOT / "scripts/judge/ruler_peritem.py"); pi = importlib.util.module_from_spec(spec); sv = sys.argv; sys.argv = ["x", "none"]; spec.loader.exec_module(pi); sys.argv = sv
    P, g = base.pick(a); byid = {r["id"]: r for r in P}; E = [json.loads(l) for l in open(OUT / "episodes.jsonl")]; (OUT / "png").mkdir(exist_ok=True)
    jobs = [(f"{r['id']}|orig", g[r["id"]], r) for r in P] + [(f"{e['pid']}|i{e['item']}", e["svg"], byid[e["pid"]]) for e in E]
    def one(x):
        key, svg, r = x; png = render_png(svg, 1000)
        if not png: return key, None
        (OUT / "png" / (key.replace("|", "_") + ".png")).write_bytes(png); return key, [pi.ask(png, r["instruction"], it) for it in r["items"]]
    with cf.ThreadPoolExecutor(4) as ex: res = dict(ex.map(one, jobs))
    json.dump(res, open(OUT / "scores.json", "w")); print("scored", sum(v is not None for v in res.values()))

def report(a):
    E = [json.loads(l) for l in open(OUT / "episodes.jsonl")]; S = json.load(open(OUT / "scores.json")); L = []
    for item in (3, 4):
        R = [e for e in E if e["item"] == item]
        if not R: continue
        acc = [e for e in R if e["accepted"]]; k = item - 1
        ops = {}
        for e in R:
            for t in e["turns"]:
                if isinstance(t["action"], dict) and t["action"].get("op"): ops[t["action"]["op"]] = ops.get(t["action"]["op"], 0) + 1
        L.append(f"item {item}: episodes {len(R)}, accepted by the measured rule {len(acc)} ({len(acc) / len(R):.0%}); turns mean {np.mean([e['n_turns'] for e in R]):.1f} (accepted {np.mean([e['n_turns'] for e in acc]) if acc else float('nan'):.1f}); operators used {ops}")
        sc = [(e, S.get(f"{e['pid']}|i{item}"), S.get(f"{e['pid']}|orig")) for e in acc]; sc = [x for x in sc if x[1] and x[2]]
        if sc:
            tp = np.array([x[1][k] for x in sc]); prof = []
            for e, s, o in sc: prof.append("destroyed" if s[0] < .5 and s[1] < .5 else "co-fail" if any(i != k and o[i] >= .5 and s[i] < .5 for i in range(6)) else "pure")
            L.append(f"   8B on the accepted edits (n={len(sc)}): item {item} p(yes) orig {np.mean([x[2][k] for x in sc]):.2f} -> {tp.mean():.2f}; flagged (<0.5) {np.mean(tp < .5):.0%}; profile {dict((p, prof.count(p)) for p in sorted(set(prof)))}")
    (OUT / "report.md").write_text("\n".join(L)); print("\n".join(L))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--items", type=int, nargs="+", default=[3, 4]); ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--n-icon", type=int, default=10); ap.add_argument("--n-illu", type=int, default=10); ap.add_argument("--max-chars", type=int, default=6000); a = ap.parse_args()
    {"run": run, "score": score, "report": report}[a.stage](a)
