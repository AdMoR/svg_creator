"""Ordered series v3 = v2 series (positives kept as built) with a better primitive form and two kinds of negatives:
 -4 wrong subject, complete / -3 wrong subject, parts removed (images of ANOTHER drawing, picked by Qwen 27B), -2 / -1 noise on the primitive form, 0 primitive form, +1..+P real parts.
The wrong-subject drawing must differ in subject from the target (27B picks the most different of 8 random candidates, then 27B checks that neither image reads as the target).
The primitive is the moment-fitted ellipse of v2, tinted toward white when the drawing leaves the ellipse mostly empty (outline icons), so no solid disc of the stroke colour.
usage: ruler_series3.py [--limit-train N] [--limit-test N]   (needs the v2 series in data/ruler/series2 and the 27B on :8098; resumable; output data/ruler/series3/)"""
import json, argparse, random, re, time, shutil, concurrent.futures as cf
from pathlib import Path
import numpy as np, requests
ROOT = Path(__file__).resolve().parents[4]
import sys; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
from ruler_series import arr, changed
from ruler_series2 import donors_from, noisy, Elem, Doc, render_png, drawings
from ruler_eval_pairjudge import ask_27b
V2 = ROOT / "data/ruler/series2"; OUT = ROOT / "data/ruler/series3"; MAXP = .25

def primitive(final, S):
    A = arr(final); ink = np.abs(A - 255).sum(-1) > 30; ys, xs = np.nonzero(ink); k = S / 256
    cx, cy = xs.mean(), ys.mean(); C = np.cov(np.stack([xs - cx, ys - cy])); w, V = np.linalg.eigh(C); r = 2 * np.sqrt(np.maximum(w, 1.0))
    px = A[ink]; strong = (255 - px).sum(-1) > 150; keep = strong & (px.sum(-1) > 150); px = px[keep] if keep.sum() > .15 * len(px) else px[px.sum(-1) > 150] if (px.sum(-1) > 150).sum() > 50 else px
    q = (px // 32) * 32 + 16; vals, cnt = np.unique(q, axis=0, return_counts=True); c = vals[cnt.argmax()].astype(float)
    cover = ink.sum() / (np.pi * r[0] * r[1]); alpha = float(np.clip(cover / .6, .25, 1.0)); c = 255 - (255 - c) * alpha   # tint toward white for sparse drawings
    col = "#%02x%02x%02x" % tuple(int(v) for v in c)
    m = .5523; pts = [(1, 0), (1, m), (m, 1), (0, 1), (-m, 1), (-1, m), (-1, 0), (-1, -m), (-m, -1), (0, -1), (m, -1), (1, -m), (1, 0)]
    P = [[round(float((cx + V[0, 0] * r[0] * u + V[0, 1] * r[1] * v) * k), 1), round(float((cy + V[1, 0] * r[0] * u + V[1, 1] * r[1] * v) * k), 1)] for u, v in pts]
    return Elem(f'fill="{col}"', [["M", P[0]]] + [["C", P[i + 1] + P[i + 2] + P[i + 3]] for i in (0, 3, 6, 9)] + [["Z", []]], "")

PROMPT = """Target subject: "{t}"

Candidate subjects:
{c}

Pick the candidate whose subject is MOST DIFFERENT from the target: a different kind of object, not a variant, relative or same category of the target (two dogs, two animals, two buildings, two vehicles, two plants all count as similar), sharing no main shapes or parts.
If no candidate is clearly different, answer null.
Answer with one JSON object only: {{"choice": <number or null>}}"""

def choose(target, cands):
    body = {"messages": [{"role": "user", "content": PROMPT.format(t=target, c="\n".join(f"{i}: {c}" for i, c in enumerate(cands)))}], "max_tokens": 40, "temperature": 0,
            "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False}}
    t = requests.post("http://127.0.0.1:8098/v1/chat/completions", json=body, timeout=600).json()["choices"][0]["message"]["content"]
    c = json.loads(t[t.index("{"): t.rindex("}") + 1]).get("choice"); return c if isinstance(c, int) and 0 <= c < len(cands) else None

def one(s, R, V2S, pool, donors):
    pid = s["pid"]; r = R[pid]; rng = random.Random(pid); rec = {"pid": pid, "split": s["split"]}
    lv = {l["level"]: l for l in s["levels"]}; top = max(lv); pos = [k for k in range(1, top + 1)]
    doc0 = Doc.parse((V2 / "png" / pid / f"L{top}.svg").read_text()); final = doc0.svg(); white = np.full_like(arr(final), 255)
    if changed(arr(final), white) < 100: return {**rec, "skip": "no ink"}
    ink = max(changed(arr(final), white), 1); own = [changed(arr((V2 / "png" / pid / f"L{k}.png").read_bytes().__class__ and Doc.parse((V2 / "png" / pid / f"L{k}.svg").read_text()).svg()), white) for k in pos]
    ell = primitive(final, doc0.S); doc = Doc(doc0.head, [ell] + doc0.elems, doc0.wrap, doc0.S); base = arr(doc.svg({0}))
    targets = [min(max(d, .08 * (k + 1) * ink), .3 * 256 * 256) for k, d in enumerate(own[:2])]; src = s["source"]; neg = None
    for sr in (src, "fragments"):
        neg = noisy(doc, {0}, targets, sr, donors, rng)
        if neg: src = sr; break
    if not neg: return {**rec, "skip": "noise did not reach the ink target"}
    # wrong-subject images chosen by the 27B
    wrong = None; tried = set()
    for _ in range(3):
        cands = rng.sample([c for c in pool if c["pid"] != pid and c["pid"] not in tried and R[c["pid"]]["instruction"] != r["instruction"]], 8); tried |= {c["pid"] for c in cands}
        ch = choose(r["instruction"], [R[c["pid"]]["instruction"] for c in cands])
        if ch is None: continue
        o = cands[ch]; olv = [l["level"] for l in o["levels"]]; otop = max(olv); mid = max(1, min(otop - 1, round(otop / 2)))
        pf, pp = (V2 / "png" / o["pid"] / f"L{otop}.png"), (V2 / "png" / o["pid"] / f"L{mid}.png")
        a, b = ask_27b(pf.read_bytes(), r["instruction"], r["items"][0]), ask_27b(pp.read_bytes(), r["instruction"], r["items"][0])
        if a is not None and b is not None and a < MAXP and b < MAXP: wrong = (o["pid"], otop, mid, a, b); break
    if not wrong: return {**rec, "skip": "no reliable wrong subject"}
    d = OUT / "png" / pid; d.mkdir(parents=True, exist_ok=True); ell_ink = changed(base, white); levels = []
    def put(lv, png, delta, **kw): (d / f"L{lv}.png").write_bytes(png); levels.append({"level": lv, "changed": round(delta / ink, 3), "path": f"{pid}/L{lv}.png", **kw})
    ow = V2 / "png" / wrong[0]; ink_of = lambda p: changed(arr(Doc.parse(p.with_suffix(".svg").read_text()).svg()), white)
    put(-4, (ow / f"L{wrong[1]}.png").read_bytes(), ink_of(ow / f"L{wrong[1]}.png"), wrong_pid=wrong[0], p27=round(wrong[3], 3))
    put(-3, (ow / f"L{wrong[2]}.png").read_bytes(), ink_of(ow / f"L{wrong[2]}.png"), wrong_pid=wrong[0], p27=round(wrong[4], 3))
    for k in (2, 1): put(-k, render_png(neg[k - 1][0], 1000), ell_ink + neg[k - 1][1])
    put(0, render_png(doc.svg({0}), 1000), ell_ink)
    for k in pos: shutil.copy(V2 / "png" / pid / f"L{k}.png", d / f"L{k}.png"); levels.append({"level": k, "changed": lv[k]["changed"], "path": f"{pid}/L{k}.png"})
    levels.sort(key=lambda l: l["level"])
    return {**rec, "source": src, "n_pos": top, "wrong_pid": wrong[0], "levels": levels}

def build(a):
    P, R = drawings(a); R = {r["id"]: r for r in R}; V2S = [json.loads(l) for l in open(V2 / "series.jsonl")]; V2S = [s for s in V2S if "levels" in s and s["n_pos"] >= 2]   # 2 build-up steps accepted (pairs) since 2026-12-27
    lim = {"test": a.limit_test, "train": a.limit_train}; keep = {sp: [s for s in V2S if s["split"] == sp][: lim[sp] or None] for sp in lim}
    pool = {sp: [s for s in V2S if s["split"] == sp] for sp in lim}; donors = donors_from(list(R.values()), random.Random(1))
    f = OUT / "series.jsonl"; done = {json.loads(l)["pid"] for l in open(f)} if f.exists() else set(); jobs = [s for sp in ("test", "train") for s in keep[sp] if s["pid"] not in done]
    print("series todo", len(jobs), flush=True); t0 = time.time(); n = 0
    def safe(s):
        try: return one(s, R, V2, pool[s["split"]], donors)
        except Exception as e: return {"pid": s["pid"], "split": s["split"], "error": repr(e)[:200]}
    with cf.ThreadPoolExecutor(2) as ex, f.open("a") as fh:
        for rec in ex.map(safe, jobs):
            n += 1
            if "error" in rec: print("  error", rec["error"], flush=True); continue
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            if n % 20 == 0 or len(jobs) <= 20: print(f"  {n}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--limit-train", type=int, default=0); ap.add_argument("--limit-test", type=int, default=0); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); build(a)
