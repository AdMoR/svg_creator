"""Build relative negatives for ALL six RULER criteria with an LLM driving the SVG harness (src/svg_drawer/generative_svg/rl/svg_harness.py).
For each positive (reference SVG + rubric) and each criterion k a builder returns an edited SVG that degrades that criterion only (measured acceptance rule, no judge in the loop).
builders: deepseek (OpenRouter, text+images) | qwen27 (local llama.cpp server on :8098 with the vision projector; start with PAR=2 SLOT_CTX=6500 bash ruler/judge_server.sh)
stages: run | render (final PNGs at 1000 px) | pairwise (8B on :8099: which image satisfies the criterion better, both orders) | report
usage: ruler_harness_build.py <stage> --builder deepseek|qwen27 [--items 1 2 3 4 5 6] [--n-icon 50] [--n-illu 50] [--turns 8]"""
import sys, os, json, base64, argparse, time, math, concurrent.futures as cf
from pathlib import Path
import numpy as np, requests
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
import ruler_make_negatives_llm as base
from svg_drawer.generative_svg.rl.svg_harness import Doc, diagnostics, RULES, OPS
TOK = [0, 0]; BUILDER = "deepseek"
TOOLS = {"jitter": 'jitter  params {"amp": 0.01-0.08}  random wobble on every coordinate of the chosen elements (fraction of the canvas; 0.01 subtle, 0.03 clear, 0.06 heavy)',
         "polygonize": 'polygonize  params {"prob": 0-1}  replaces that share of curve/arc segments of the chosen elements by straight lines',
         "quantize": 'quantize  params {"grid": 0.02-0.12}  snaps coordinates of the chosen elements to a coarse grid (jagged, blocky contours)',
         "stretch": 'stretch  params {"sx": 0.4-1.8, "sy": 0.4-1.8}  squashes/stretches each chosen element about its own centre',
         "scramble": 'scramble  params {"rot": 0-180, "move": 0-0.3}  rotates (max degrees) and displaces (max fraction of the canvas) each chosen element at random',
         "drop": 'drop  params {}  removes the chosen elements',
         "cut": 'cut  params {"prob": 0.02-0.1}  turns that share of the segments of the chosen elements into gaps (broken contours); destructive on filled shapes, use a small prob, undo if the drawing is damaged',
         "fragments": 'fragments  params {"n": 3-40, "size": 0.01-0.05}  adds n small stray shapes in the drawing colours (ids ignored); the cleanest way to make a rendering look unfinished, try it first',
         "recolor": 'recolor  params {"hue": 60-200}  rotates the hue of the chosen elements (gray/black parts become coloured): clashing colours',
         "opacity": 'opacity  params {"value": 0.1-0.6}  sets the fill opacity of the chosen elements (washed-out parts)',
         "scale_all": 'scale_all  params {"s": 0.1-1.5}  scales the whole drawing about the canvas centre (ids ignored)',
         "shift_all": 'shift_all  params {"dx": -0.8..0.8, "dy": -0.8..0.8}  moves the whole drawing as fractions of the canvas (ids ignored)'}
THRESH = {1: "change_rel >= 0.6 AND ink_ratio >= 0.5 AND 0.6 <= bbox_ratio <= 1.6", 2: "0.1 <= change_rel <= 0.8 AND ink_ratio >= 0.35 AND bbox_ratio >= 0.5",
          3: "0.25 <= change_rel <= 1.5 AND 0.8 <= bbox_ratio <= 1.25 AND 0.7 <= ink_ratio <= 1.4",
          4: "(center_shift >= 0.3 OR ink_ratio <= 0.55 OR (bbox_ratio <= 0.3 AND center_shift >= 0.15)) AND ink_ratio >= 0.04",
          5: "0.05 <= change_rel <= 0.9 AND 0.8 <= ink_ratio <= 1.5 AND bbox_ratio >= 0.8", 6: "color_change >= 0.3 AND 0.9 <= ink_ratio <= 1.1 AND 0.9 <= bbox_ratio <= 1.1"}
HOW = {1: "Scramble the pieces so the subject no longer reads as what the instruction describes, keeping the same canvas use.", 2: "Remove one or two elements that are distinctive parts the instruction names; keep the rest intact.",
       3: "Degrade the contours and proportions (wobbly, faceted, blocky, distorted) without moving or rescaling the drawing.", 4: "Push the drawing off-centre or partly off the canvas, optionally also shrinking it; do not alter the shapes.",
       5: "Add stray fragments or break contours so the rendering looks unfinished; keep size and placement.", 6: "Recolour or wash out a subset of the elements so the colours clash with the rest; shapes stay unchanged."}
PROMPT = """You are building a controlled counterfactual test image for an SVG image judge. You cannot write SVG; you edit the drawing with a small toolbox and a measuring harness.

Drawing instruction: "{q}"
TARGET RUBRIC ITEM {k}: {title}
Description: {description}
Scoring guide: {guide}
Goal: make the drawing clearly WORSE on this item only (about the 0.1-0.3 band of the guide), leaving the other aspects as they are. {how}
The harness accepts the edit as soon as, measured on the render against the original: {thresh}
(change_rel = changed pixels / the original ink area; color_change = share of the original ink whose colour changed; bbox_ratio = size of the ink bounding box vs the original; ink_ratio = ink area vs the original; center_shift = move of the ink box centre as a fraction of the canvas.)

TOOLBOX (each apply works on the current state; ids = element ids to edit, [] means all):
{tools}

ELEMENTS (bbox_pct = x0,y0,x1,y1 in % of the canvas; ink_share = share of the drawing's ink):
{table}

HISTORY (oldest first):
{history}

CURRENT MEASUREMENT vs original: {metrics}

Two images follow: the ORIGINAL render, then the CURRENT render.
Answer with ONE JSON object only: {{"action": "apply", "op": "<operator>", "ids": [..], "params": {{..}}, "why": "<short>"}} or {{"action": "undo"}}. Prefer elements with a large ink_share; raise the strength if the measured effect is too small, lower it if the drawing is destroyed."""

def b64(png): return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}

def call(content):
    for a in range(3):
        try:
            if BUILDER == "deepseek":
                body = {"model": base.MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 600, "temperature": 0, "reasoning": {"effort": "none", "exclude": True}, "response_format": {"type": "json_object"}}
                r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]}, json=body, timeout=300)
                if r.status_code == 200 and r.json().get("choices"):
                    j = r.json(); TOK[0] += j.get("usage", {}).get("prompt_tokens", 0); TOK[1] += j.get("usage", {}).get("completion_tokens", 0); return json.loads(j["choices"][0]["message"]["content"])
            else:
                body = {"messages": [{"role": "user", "content": content}], "max_tokens": 400, "temperature": 0, "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False}}
                j = requests.post("http://127.0.0.1:8098/v1/chat/completions", json=body, timeout=900).json(); return json.loads(j["choices"][0]["message"]["content"])
        except Exception: pass
        time.sleep(2 * (a + 1))

def episode(r, g, item, turns):
    k = item - 1; orig = Doc.parse(g[r["id"]]); it = r["items"][k]; rec = {"pid": r["id"], "item": item, "builder": BUILDER, "turns": [], "accepted": False, "n_elems": len(orig.elems)}
    if item == 2 and len(orig.elems) < 2: rec.update(svg=orig.svg(), n_turns=0, final_metrics=None, skipped="single element"); return rec
    t0 = time.time(); stack = [orig]; hist = []; tab = sorted(orig.table(), key=lambda x: -x["ink_share"])[:30]; table = json.dumps(tab); po = orig.render(384)
    tools = "\n".join("- " + TOOLS[o] for o in OPS[item]); ok_fn = RULES[item][1]
    for t in range(1, turns + 1):
        cur = stack[-1]; m = diagnostics(orig, cur) if len(stack) > 1 else {"change_rel": 0, "color_change": 0, "ink_ratio": 1, "bbox_ratio": 1, "center_shift": 0}
        p = PROMPT.format(q=r["instruction"], k=item, title=it["title"], description=it["description"], guide=it["guide"], how=HOW[item], thresh=THRESH[item], tools=tools, table=table, history="\\n".join(hist) or "(nothing yet)", metrics=json.dumps(m))
        a = call([{"type": "text", "text": p}, b64(po), b64(cur.render(384))]); step = {"turn": t, "action": a}
        if not isinstance(a, dict) or a.get("action") not in ("apply", "undo"): step["error"] = "bad action"; rec["turns"].append(step); hist.append(f"turn {t}: invalid answer, use the JSON format"); continue
        if a["action"] == "undo":
            if len(stack) > 1: stack.pop()
            hist.append(f"turn {t}: undo"); rec["turns"].append(step); continue
        op = a.get("op")
        if op not in OPS[item]: step["error"] = f"operator {op} not allowed"; rec["turns"].append(step); hist.append(f"turn {t}: operator {op} is not available for this item"); continue
        try: new = stack[-1].apply(op, [int(i) for i in a.get("ids", [])], a.get("params", {}) or {}, seed=t)
        except Exception as e: step["error"] = str(e)[:100]; rec["turns"].append(step); hist.append(f"turn {t}: error {str(e)[:80]}"); continue
        m = diagnostics(orig, new); step["metrics"] = m; rec["turns"].append(step)
        if m.get("error"): hist.append(f"turn {t}: {op} gave an invalid drawing"); continue
        stack.append(new); hist.append(f"turn {t}: {op} ids={a.get('ids')} params={a.get('params')} -> {json.dumps(m)}")
        if ok_fn(m): rec["accepted"] = True; break
    rec["svg"] = stack[-1].svg(); rec["final_metrics"] = diagnostics(orig, stack[-1]) if len(stack) > 1 else None; rec["n_turns"] = len(rec["turns"]); rec["seconds"] = round(time.time() - t0, 1); return rec

SET = os.environ.get("RULER_SET", "")
def outdir(): d = ROOT / f"data/ruler/harness_{BUILDER}{'_' + SET if SET else ''}"; (d / "png").mkdir(parents=True, exist_ok=True); return d

def positives(a):
    if SET:
        R = [json.loads(l) for l in open(ROOT / f"data/ruler/{SET}/drawings.jsonl")]; R.sort(key=lambda r: r["split"] != "test")   # test drawings first
        return R, {r["id"]: r["svg"] for r in R}
    class A: n_icon, n_illu, max_chars = a.n_icon, a.n_illu, 10 ** 9
    return base.pick(A)

def safe_episode(r, g, item, turns):
    try: return episode(r, g, item, turns)
    except Exception as e: return {"pid": r["id"], "item": item, "builder": BUILDER, "turns": [], "accepted": False, "n_turns": 0, "svg": None, "error": str(e)[:200]}

def run(a):
    P, g = positives(a); P = P[: a.limit] if a.limit else P; f = outdir() / "episodes.jsonl"; done = {(json.loads(l)["pid"], json.loads(l)["item"]) for l in f.open()} if f.exists() else set()
    jobs = [(r, it) for r in P for it in a.items if (r["id"], it) not in done]; print(BUILDER, "episodes todo", len(jobs), flush=True); t0 = time.time(); n = 0
    with cf.ThreadPoolExecutor(6 if BUILDER == "deepseek" else 2) as ex, f.open("a") as fh:
        for rec in ex.map(lambda j: safe_episode(j[0], g, j[1], a.turns), jobs):
            fh.write(json.dumps(rec) + "\n"); fh.flush(); n += 1
            if n % 10 == 0: print(f"  {n}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    print("done in %.0fs" % (time.time() - t0), "tokens", TOK, "approx cost $%.3f" % (TOK[0] * 0.15e-6 + TOK[1] * 0.6e-6) if BUILDER == "deepseek" else "")

def render(a):
    from svg_drawer.common.seeds.render import render_png
    P, g = positives(a); d = outdir(); pos = ROOT / "data/ruler/harness_pos"; pos.mkdir(parents=True, exist_ok=True)
    for r in P:
        if not (pos / f"{r['id']}.png").exists():
            png = render_png(g[r["id"]], 1000); (pos / f"{r['id']}.png").write_bytes(png) if png else None
    n = 0
    for l in open(d / "episodes.jsonl"):
        e = json.loads(l)
        if e["accepted"]:
            png = render_png(e["svg"], 1000)
            if png: (d / "png" / f"{e['pid']}_i{e['item']}.png").write_bytes(png); n += 1
    print("rendered", n)

Q = 'Two images (A and B) were drawn for this instruction: "{q}"\nCriterion: {title}\nDescription: {description}\nScoring guide: {guide}\n\nQuestion: judging only this criterion, which image satisfies it better? Answer with exactly one letter: A or B.'
def pairwise(a):
    import importlib.util
    spec = importlib.util.spec_from_file_location("pi", ROOT / "scripts/judge/ruler_peritem.py"); pi = importlib.util.module_from_spec(spec); sv = sys.argv; sys.argv = ["x", "none"]; spec.loader.exec_module(pi); sys.argv = sv
    P, g = positives(a); byid = {r["id"]: r for r in P}; d = outdir(); E = [json.loads(l) for l in open(d / "episodes.jsonl")]; E = [e for e in E if e["accepted"] and (d / "png" / f"{e['pid']}_i{e['item']}.png").exists()]
    def pA(x, y, r, it):
        body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "Image A:"}, pi.img(x), {"type": "text", "text": "Image B:"}, pi.img(y), {"type": "text", "text": Q.format(q=r["instruction"], title=it["title"], description=it["description"], guide=it["guide"])}]}], "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 20}
        top = requests.post("http://127.0.0.1:8099/v1/chat/completions", json=body, timeout=600).json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        aa = sum(math.exp(t["logprob"]) for t in top if t["token"].strip() == "A"); bb = sum(math.exp(t["logprob"]) for t in top if t["token"].strip() == "B"); return aa / (aa + bb) if aa + bb else 0.5
    def one(e):
        r = byid[e["pid"]]; o = (ROOT / f"data/ruler/harness_pos/{e['pid']}.png").read_bytes(); n = (d / "png" / f"{e['pid']}_i{e['item']}.png").read_bytes(); it = r["items"][e["item"] - 1]
        return {"pid": e["pid"], "item": e["item"], "p_orig": 0.5 * (pA(o, n, r, it) + 1 - pA(n, o, r, it))}
    with cf.ThreadPoolExecutor(4) as ex: R = list(ex.map(one, E))
    json.dump(R, open(d / "pairwise.json", "w")); print("pairwise", len(R))

def report(a):
    d = outdir(); E = [json.loads(l) for l in open(d / "episodes.jsonl")]; PW = {(x["pid"], x["item"]): x["p_orig"] for x in json.load(open(d / "pairwise.json"))} if (d / "pairwise.json").exists() else {}; L = [f"builder {BUILDER}"]
    L += ["| item | episodes | skipped | accepted | turns (acc.) | s/episode | original preferred (8B pairwise) | strongly (>0.9) |", "|---|---|---|---|---|---|---|---|"]
    for it in range(1, 7):
        R = [e for e in E if e["item"] == it]
        if not R: continue
        sk = sum(1 for e in R if e.get("skipped")); acc = [e for e in R if e["accepted"]]; pw = np.array([PW[(e["pid"], it)] for e in acc if (e["pid"], it) in PW])
        L.append(f"| {it} | {len(R)} | {sk} | {len(acc)} ({len(acc) / max(len(R) - sk, 1):.0%}) | {np.mean([e['n_turns'] for e in acc]) if acc else float('nan'):.1f} | {np.mean([e.get('seconds', 0) for e in R]):.0f} | {np.mean(pw > .5) if len(pw) else float('nan'):.0%} (n={len(pw)}) | {np.mean(pw > .9) if len(pw) else float('nan'):.0%} |")
    (outdir() / "report.md").write_text("\n".join(L)); print("\n".join(L))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--builder", default="deepseek"); ap.add_argument("--items", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6]); ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--n-icon", type=int, default=50); ap.add_argument("--n-illu", type=int, default=50); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args(); BUILDER = a.builder
    {"run": run, "render": render, "pairwise": pairwise, "report": report}[a.stage](a)
