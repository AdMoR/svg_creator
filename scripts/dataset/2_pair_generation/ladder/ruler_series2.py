"""Ordered series v2 for list-wise ranking on concept readability (no grading stage).
level 0 = a primitive form (one ellipse fitted to the ink mass, in the dominant colour: it does not reveal the subject);
+1..+8 add real parts, up to the finished drawing at the top; -1..-2 add noise to the primitive form, with as much changed ink as +1 / +2.
Noise: 80% shapes taken from other drawings, 20% made from scratch (polygon / stroke / fragments; "blob" only in the test split).
Order: -2 < -1 < 0 < +1 < ... < +P  (4 to 11 images). Qwen 27B only assigns parts to stages; code assembles everything.
usage: ruler_series2.py [--limit-train N] [--limit-test N] [--retry "parser mismatch"]   (27B on :8098; resumable; output data/ruler/series2/)"""
import json, argparse, random, time, concurrent.futures as cf
from pathlib import Path
import numpy as np, requests
ROOT = Path(__file__).resolve().parents[4]
import sys; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
from ruler_series import arr, changed, b64, load, units, highlight, noisy, split_path, SYN
from svg_drawer.generative_svg.rl.svg_harness import Doc, Elem
from svg_drawer.common.seeds.render import render_png
OUT = ROOT / "data/ruler/series2"; MAXPOS = 8; MINSTEP = .02; K_MIN_INK = .02

PROMPT = """A finished SVG drawing was described as: "{q}"

The first image is the finished drawing. It is made of {n} parts. Each following image shows one part in red over a faded copy of the drawing.

Assign every part to one of {K} build-up stages, numbered 1 to {K}, so that the drawing is built up progressively and each stage adds a similar amount of visible change.
Stage 1 holds the largest, most central parts (main body, background, silhouette-defining shapes). Later stages add parts that make the subject more recognisable and complete.
The last stages hold the finest details, peripheral elements, tiny parts and small colour accents.
Keep parts of one object together and both members of a symmetric pair in the same stage.
Every part id from 0 to {last} appears exactly once, and every stage has at least one part.
Answer with one JSON object only: {{"stages": [[ids of stage 1], [ids of stage 2], ...]}}"""

def plan(doc, U, instruction):
    n = len(U); K = min(MAXPOS, n)
    content = [{"type": "text", "text": "Finished drawing:"}, b64(doc.render(640))]
    for i, u in enumerate(U): content += [{"type": "text", "text": f"Part {i}:"}, b64(highlight(doc, u))]
    content.append({"type": "text", "text": PROMPT.format(q=instruction, n=n, K=K, last=n - 1)})
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": 900, "temperature": 0, "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False}}
    j = requests.post("http://127.0.0.1:8098/v1/chat/completions", json=body, timeout=900).json(); txt = j["choices"][0]["message"]["content"]
    seen = set(); S = []
    for s in json.loads(txt[txt.index("{"): txt.rindex("}") + 1])["stages"][:K]:
        ids = [i for i in s if isinstance(i, int) and 0 <= i < n and i not in seen]; seen.update(ids)
        if ids: S.append(ids)
    if not S: raise ValueError("empty plan")
    S[-1] += [i for i in range(n) if i not in seen]; return S

def primitive(final, S):
    """One ellipse with the same centre and second moments as the ink of the finished drawing, in its dominant (not too dark) colour. Returns an Elem in document units."""
    A = arr(final); ink = np.abs(A - 255).sum(-1) > 30; ys, xs = np.nonzero(ink); k = S / 256
    cx, cy = xs.mean(), ys.mean(); C = np.cov(np.stack([xs - cx, ys - cy])); w, V = np.linalg.eigh(C); r = 2 * np.sqrt(np.maximum(w, 1.0))
    px = A[ink]; strong = (255 - px).sum(-1) > 150; keep = strong & (px.sum(-1) > 150); px = px[keep] if keep.sum() > .15 * len(px) else px[px.sum(-1) > 150] if (px.sum(-1) > 150).sum() > 50 else px; q = (px // 32) * 32 + 16
    vals, cnt = np.unique(q, axis=0, return_counts=True); col = "#%02x%02x%02x" % tuple(int(v) for v in vals[cnt.argmax()])
    m = .5523; pts = [(1, 0), (1, m), (m, 1), (0, 1), (-m, 1), (-1, m), (-1, 0), (-1, -m), (-m, -1), (0, -1), (m, -1), (1, -m), (1, 0)]
    P = [[round(float((cx + V[0, 0] * r[0] * u + V[0, 1] * r[1] * v) * k), 1), round(float((cy + V[1, 0] * r[0] * u + V[1, 1] * r[1] * v) * k), 1)] for u, v in pts]
    return Elem(f'fill="{col}"', [["M", P[0]]] + [["C", P[i + 1] + P[i + 2] + P[i + 3]] for i in (0, 3, 6, 9)] + [["Z", []]], "")

def cumulate(doc, U, S, white):
    """Stages -> cumulative element sets (indices of doc, ellipse excluded); a step that changes less than 2% of the final ink is merged into the next one."""
    ink = max(changed(arr(doc.svg(set(range(1, len(doc.elems))))), white), 1); have = set(); sets = []
    for s in S: have |= {i for k in s for i in U[k]}; sets.append(set(have))
    keep = []; prev = white
    for s in sets[:-1]:
        a = arr(doc.svg(s))
        if changed(a, prev) >= MINSTEP * ink: keep.append(s); prev = a
    if keep and changed(arr(doc.svg(sets[-1])), prev) < MINSTEP * ink: keep.pop()   # the last step must also be visible
    keep.append(sets[-1]); return keep, ink

def donors_from(R, rng, n=160, per=10):
    """Visible shapes from other drawings (train split only)."""
    out = []
    for r in rng.sample([r for r in R if r["split"] == "train"], min(n, len(R))):
        try:
            els = [p for e in Doc.parse(r["svg"]).elems for p in split_path(e)]
            els = [e for e in els if (lambda b: (b[2] - b[0]) * (b[3] - b[1]) > 4e-4 * 256 * 256)(e.bbox())]; rng.shuffle(els); out += els[:per]
        except Exception: pass
    return out

def noise_source(split, rng):
    u = rng.random()
    if u < .8: return "other"
    kind = rng.choice(SYN)
    return "blob" if split == "test" and u < .9 else kind

def one(r, donors):
    rng = random.Random(r["id"]); rec = {"pid": r["id"], "split": r["split"]}; t0 = time.time()
    doc0 = load(r["svg"])
    if doc0 is None: return {**rec, "skip": "parser mismatch"}
    U = units(doc0)
    if len(U) < 2: return {**rec, "skip": "single shape"}
    final = doc0.svg(); white = np.full_like(arr(final), 255)
    if changed(arr(final), white) < K_MIN_INK * 256 * 256: return {**rec, "skip": "too little ink"}
    S = plan(doc0, U, r["instruction"]); t1 = time.time()
    ell = primitive(final, doc0.S); doc = Doc(doc0.head, [ell] + doc0.elems, doc0.wrap, doc0.S); U1 = [[i + 1 for i in u] for u in U]; base = arr(doc.svg({0}))
    sets, ink = cumulate(doc, U1, S, white)
    if len(sets) < 2: return {**rec, "skip": "fewer than two visible steps"}
    own = [changed(arr(doc.svg(s)), white) for s in sets]   # ink of each positive level
    targets = [min(max(d, .08 * (k + 1) * ink), .3 * 256 * 256) for k, d in enumerate(own[:2])]   # noise adds as much ink as +1 / +2 show
    source = noise_source(r["split"], rng); neg = None
    for src in (source, "fragments"):
        neg = noisy(doc, {0}, targets, src, donors, rng)
        if neg: source = src; break
    if not neg: return {**rec, "skip": "noise did not reach the ink target"}
    ell_ink = changed(base, white); d = OUT / "png" / r["id"]; d.mkdir(parents=True, exist_ok=True); levels = []
    items = [(-k, neg[k - 1][0], ell_ink + neg[k - 1][1]) for k in range(len(neg), 0, -1)] + [(0, doc.svg({0}), ell_ink)] + [(k + 1, doc.svg(sets[k]), own[k]) for k in range(len(sets))]
    for lv, svg, delta in items:
        (d / f"L{lv}.png").write_bytes(render_png(svg, 1000)); (d / f"L{lv}.svg").write_text(svg); levels.append({"level": lv, "changed": round(delta / ink, 3)})
    return {**rec, "source": source, "n_units": len(U), "n_pos": len(sets), "levels": levels, "plan_s": round(t1 - t0, 1), "total_s": round(time.time() - t0, 1)}

def drawings(a):
    old = ROOT / "data/ruler/series/extra.jsonl"
    R = [json.loads(l) for f in (ROOT / "data/ruler/full/drawings.jsonl", old, ROOT / "data/ruler/series/extra10k.jsonl", ROOT / "data/ruler/series/extra_rest.jsonl", ROOT / "data/ruler/csvg/drawings.jsonl") if f.exists() for l in open(f)]
    te = [r for r in R if r["split"] == "test"][: a.limit_test or None]; tr = [r for r in R if r["split"] == "train"][: a.limit_train or None]; return te + tr, R

def build(a):
    P, R = drawings(a); donors = donors_from(R, random.Random(1)); f = OUT / "series.jsonl"
    if a.retry and f.exists():   # drop the records skipped for these reasons (kept in a backup) so they are rebuilt
        old = [json.loads(l) for l in open(f)]; drop = [r for r in old if r.get("skip") in a.retry]
        if drop:
            bak = f.with_name(f"series.before_retry_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"); bak.write_text("".join(json.dumps(r) + "\n" for r in old))
            f.write_text("".join(json.dumps(r) + "\n" for r in old if r.get("skip") not in a.retry)); print(f"retry: {len(drop)} records dropped, backup {bak.name}", flush=True)
    done = {json.loads(l)["pid"] for l in open(f)} if f.exists() else set()
    jobs = [r for r in P if r["id"] not in done]; print("series todo", len(jobs), "donor shapes", len(donors), flush=True); t0 = time.time(); n = 0
    def safe(r):
        try: return one(r, donors)
        except Exception as e: return {"pid": r["id"], "split": r["split"], "error": repr(e)[:200]}
    with cf.ThreadPoolExecutor(2) as ex, f.open("a") as fh:
        for rec in ex.map(safe, jobs):
            n += 1
            if "error" in rec: print("  error", rec["error"], flush=True); continue   # not written: retried on the next run
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            if n % 20 == 0 or len(jobs) <= 20: print(f"  {n}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--limit-train", type=int, default=0); ap.add_argument("--limit-test", type=int, default=0)
    ap.add_argument("--retry", nargs="*", default=[], help='rebuild the series skipped for these reasons, e.g. --retry "parser mismatch"'); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); build(a)
