"""Ask a strong LLM (DeepSeek V4.1 Flash via OpenRouter, text only) to edit a reference SVG so that it fails ONE rubric item (visual-quality items 3 or 4) while
everything else stays unchanged, at two strengths (mild = guide band 0.4-0.6, strong = 0.1-0.3). Then render and score the original and the edits with the 8B per-item yes/no
teacher (llama.cpp on :8099) to measure how reliable the negatives are.
stages: gen (DeepSeek, needs OPENROUTER_API_KEY) | score (needs the 8B server) | report
usage: ruler_make_negatives_llm.py <gen|score|report> [--n-icon 10] [--n-illu 10] [--max-chars 6000]"""
import sys, os, json, argparse, time, concurrent.futures as cf
from pathlib import Path
import numpy as np, requests
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "data/ruler/llm_negatives"; OUT.mkdir(parents=True, exist_ok=True)
MODEL = "deepseek/deepseek-v4.1-flash-1017"
BANDS = {"mild": "0.4-0.6", "strong": "0.1-0.3"}
PROMPT = """You create controlled counterfactual test images for an SVG image judge.

Drawing instruction: "{q}"

The judge scores the rendered SVG on six rubric items. You are given the SVG source and ONE target item. Edit the SVG so that the target item falls in the {band} band of its scoring guide, while the other five items stay exactly as they were.

TARGET ITEM {k}: {title}
Description: {description}
Scoring guide: {guide}

The other five items must NOT be affected (the subject and all its required parts stay present and recognisable, colours and style stay the same, the rendering stays clean and valid):
{others}

Rules:
- Change only what the target item measures. {hint}
- Do not add text, do not remove the subject, do not change colours or the drawing style, keep the SVG valid (same viewBox, closed tags).
- The result must clearly differ from the original; use the {strength} strength (mild = noticeable but the item is only partly failed; strong = clearly failed but the subject is still recognisable).
Return JSON only: {{"change": "one sentence naming what you changed", "svg": "<the complete edited SVG source>"}}

SVG source:
{svg}"""
HINT = {2: "Item 3 is about silhouette and form refinement (smooth contours, proportions, no crude primitives or wobbly outlines): edit the shapes' geometry, not the placement, scale or colour.",
        3: "Item 4 is about composition and canvas use (scale, placement, centring, margins, hierarchy): change the subject's placement/scale/cropping (for example with a transform), not the shapes themselves."}

def gt_map():
    import pandas as pd; g = {}
    for f in ("RULER_Icon_19k.parquet", "RULER_Illustration_11k.parquet"):
        d = pd.read_parquet(ROOT / "data/ruler_paper" / f)
        for e, r in zip(d.extra_info, d.reward_model): g[e["id"]] = r["ground_truth"]["gt_code"]
    return g

def pick(a):
    J = [json.loads(l) for l in open(ROOT / "data/ruler/paper_eval.jsonl")]; g = gt_map(); out = []
    for src, n in (("icon", a.n_icon), ("illustration", a.n_illu)):
        out += [r for r in J[:100][:50] + J[100:][:50] if r["source"] == src and len(g[r["id"]]) <= a.max_chars][:n]
    return out, g

def llm(prompt):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 8000, "temperature": 0, "reasoning": {"effort": "none", "exclude": True}, "response_format": {"type": "json_object"}}
    for a in range(3):
        r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]}, json=body, timeout=300)
        if r.status_code == 200 and r.json().get("choices"):
            j = r.json(); return j["choices"][0]["message"]["content"], j.get("usage", {})
        time.sleep(3 * (a + 1))
    return None, {}

def gen(a):
    P, g = pick(a); f = OUT / "edits.jsonl"; done = {json.loads(l)["key"] for l in f.open()} if f.exists() else set(); jobs = []
    for r in P:
        for k in (2, 3):
            for s in ("mild", "strong"):
                key = f"{r['id']}|i{k + 1}|{s}"
                if key not in done: jobs.append((key, r, k, s))
    print("edits todo", len(jobs), flush=True); tok = [0, 0]
    def one(j):
        key, r, k, s = j; it = r["items"][k]; others = "\n".join(f"- {x['title']}: {x['description']}" for i, x in enumerate(r["items"]) if i != k)
        p = PROMPT.format(q=r["instruction"], band=BANDS[s], k=k + 1, title=it["title"], description=it["description"], guide=it["guide"], others=others, hint=HINT[k], strength=s, svg=g[r["id"]])
        t, u = llm(p); tok[0] += u.get("prompt_tokens", 0); tok[1] += u.get("completion_tokens", 0)
        try: o = json.loads(t); return {"key": key, "pid": r["id"], "item": k, "strength": s, "change": o.get("change"), "svg": o.get("svg")}
        except Exception: return {"key": key, "pid": r["id"], "item": k, "strength": s, "change": None, "svg": None, "raw": (t or "")[:300]}
    with cf.ThreadPoolExecutor(8) as ex, f.open("a") as fh:
        for r in ex.map(one, jobs): fh.write(json.dumps(r) + "\n"); fh.flush()
    print("tokens in/out", tok, "approx cost $%.3f" % (tok[0] * 0.15e-6 + tok[1] * 0.6e-6), flush=True)

def score(a):
    import base64
    from svg_drawer.common.seeds.render import render_png
    from svg_drawer.generative_svg.rl.ruler_judge import is_blank
    sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]; import importlib.util
    spec = importlib.util.spec_from_file_location("pi", ROOT / "scripts/judge/ruler_peritem.py"); pi = importlib.util.module_from_spec(spec); sys.argv = ["x", "none"]; spec.loader.exec_module(pi)
    P, g = pick(a); byid = {r["id"]: r for r in P}; E = [json.loads(l) for l in open(OUT / "edits.jsonl")]
    items = [(f"{r['id']}|orig", g[r["id"]], r) for r in P] + [(e["key"], e["svg"], byid[e["pid"]]) for e in E if e["svg"]]
    (OUT / "png").mkdir(exist_ok=True); res = {}
    def one(x):
        key, svg, r = x; png = render_png(svg, 1000)
        if not png or is_blank(png): return key, None
        (OUT / "png" / (key.replace("|", "_") + ".png")).write_bytes(png)
        return key, [pi.ask(png, r["instruction"], it) for it in r["items"]]
    with cf.ThreadPoolExecutor(4) as ex:
        for k, v in ex.map(one, items): res[k] = v
    json.dump(res, open(OUT / "scores.json", "w")); print("scored", sum(v is not None for v in res.values()), "of", len(items), "(render failures:", sum(v is None for v in res.values()), ")")

def report(a):
    res = json.load(open(OUT / "scores.json")); E = {e["key"]: e for e in map(json.loads, open(OUT / "edits.jsonl"))}; L = []
    n_edit = len(E); n_svg = sum(1 for e in E.values() if e["svg"]); n_ok = sum(1 for k in E if res.get(k) is not None)
    L.append(f"edits asked {n_edit}, returned an SVG {n_svg}, rendered non-blank {n_ok}")
    orig = {k.split("|")[0]: v for k, v in res.items() if k.endswith("|orig") and v}
    L.append("original reference p(yes) per item (mean): " + str(np.round(np.mean(list(orig.values()), 0), 2)))
    L += ["", "| target item | strength | n | target p(yes) orig -> edit | other items p(yes) orig -> edit | target dropped below 0.5 | clean success (target <0.5 and items 1,2,5,6 stay >=0.5) | monotone mild>=strong |", "|---|---|---|---|---|---|---|---|"]
    for k in (2, 3):
        for s in ("mild", "strong"):
            rows = []
            for key, e in E.items():
                if e["item"] != k or e["strength"] != s or res.get(key) is None or e["pid"] not in orig: continue
                o = np.array(orig[e["pid"]]); v = np.array(res[key]); rows.append((o, v))
            if not rows: continue
            o = np.array([r[0] for r in rows]); v = np.array([r[1] for r in rows]); oth = [i for i in range(6) if i != k]; keep = [0, 1, 4, 5]
            succ = np.mean((v[:, k] < .5) & (v[:, keep] >= .5).all(1)); drop = np.mean(v[:, k] < .5)
            L.append(f"| item {k + 1} | {s} | {len(rows)} | {o[:, k].mean():.2f} -> {v[:, k].mean():.2f} | {o[:, oth].mean():.2f} -> {v[:, oth].mean():.2f} | {drop:.0%} | {succ:.0%} | |")
    mono = []
    for k in (2, 3):
        for pid in orig:
            a1, a2 = res.get(f"{pid}|i{k + 1}|mild"), res.get(f"{pid}|i{k + 1}|strong")
            if a1 and a2: mono.append(a1[k] >= a2[k] - 0.05)
    L.append(f"\nmild >= strong on the target item (within 0.05): {np.mean(mono):.0%} of {len(mono)} pairs")
    (OUT / "report.md").write_text("\n".join(L)); print("\n".join(L))
    # contact sheet: first 4 prompts, original + 4 edits
    from PIL import Image, ImageDraw
    pids = list(orig)[:4] + list(orig)[10:13]; tiles = []
    for pid in pids:
        row = Image.new("RGB", (5 * 200, 218), "white"); d = ImageDraw.Draw(row)
        for j, (key, lab) in enumerate([(f"{pid}|orig", "orig"), (f"{pid}|i3|mild", "i3 mild"), (f"{pid}|i3|strong", "i3 strong"), (f"{pid}|i4|mild", "i4 mild"), (f"{pid}|i4|strong", "i4 strong")]):
            p = OUT / "png" / (key.replace("|", "_") + ".png"); v = res.get(key)
            if p.exists(): row.paste(Image.open(p).convert("RGB").resize((200, 200)), (j * 200, 18))
            d.text((j * 200 + 3, 2), lab + (" p(yes) " + " ".join(f"{x:.1f}" for x in v) if v else " (no render)"), fill=(0, 0, 0))
        tiles.append(row)
    sheet = Image.new("RGB", (1000, 218 * len(tiles)), "white")
    for i, t in enumerate(tiles): sheet.paste(t, (0, 218 * i))
    sheet.save(OUT / "sheet.png")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--n-icon", type=int, default=10); ap.add_argument("--n-illu", type=int, default=10); ap.add_argument("--max-chars", type=int, default=6000); a = ap.parse_args()
    {"gen": gen, "score": score, "report": report}[a.stage](a)
