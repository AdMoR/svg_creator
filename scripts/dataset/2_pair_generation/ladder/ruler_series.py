"""Ordered series for list-wise ranking on concept readability.
level 0 = core shape; +1..+3 add real parts (+top = the finished drawing); -1..-3 add noise to the core, with as much changed ink as the matching + level.
Order: -3 < -2 < -1 < 0 < +1 < +2 < +3 (3, 5 or 7 images). Qwen 27B only assigns parts to stages; code splits, assembles and adds noise.
usage: ruler_series.py build|grade [--limit-train N] [--limit-test N]   (27B on :8098; resumable; output data/ruler/series/)"""
import json, re, io, base64, argparse, random, time, concurrent.futures as cf
from pathlib import Path
import numpy as np, requests
from PIL import Image
ROOT = Path(__file__).resolve().parents[4]
import sys; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
from svg_drawer.generative_svg.rl.svg_harness import Doc, Elem
from svg_drawer.common.seeds.render import render_png
OUT = ROOT / "data/ruler/series"; SYN = ["polygon", "stroke", "fragments"]; HELD = "blob"; MAXU = 30

def arr(svg, size=256): return np.asarray(Image.open(io.BytesIO(render_png(svg, size))).convert("RGB"), dtype=np.int16)
def changed(a, b): return int((np.abs(a - b).sum(-1) > 30).sum())
def b64(png): return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}

# ---- split compound paths into contours, holes kept with their outer contour -------------------------------------------------------------
def inside(pt, poly):
    x, y = pt; c = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1: c = not c
    return c

def split_path(e):
    subs = []
    for c, a in e.cmds:
        if c == "M" or not subs: subs.append([])
        subs[-1].append([c, a])
    if len(subs) < 2: return [e]
    polys = [[(a[-2], a[-1]) for c, a in s if len(a) >= 2] for s in subs]
    box = [(min(x for x, _ in p), min(y for _, y in p), max(x for x, _ in p), max(y for _, y in p)) if p else (0, 0, 0, 0) for p in polys]
    area = [(b[2] - b[0]) * (b[3] - b[1]) for b in box]; order = sorted(range(len(subs)), key=lambda i: -area[i]); groups = []
    for i in order:
        for g in groups:
            j = g[0]
            if polys[i] and len(polys[j]) > 2 and box[j][0] <= box[i][0] and box[j][1] <= box[i][1] and box[j][2] >= box[i][2] and box[j][3] >= box[i][3] and inside(polys[i][0], polys[j]): g.append(i); break
        else: groups.append([i])
    return [Elem(e.attrs, [c for i in sorted(g) for c in subs[i]], e.transform) for g in sorted(groups, key=min)]

def load(svg):
    """Doc with split paths when the split renders like the source, else the unsplit paths; None if the parser does not reproduce the source."""
    raw = arr(svg); d = Doc.parse(svg)
    if changed(raw, arr(d.svg())) > 60: return None
    s = Doc(d.head, [p for e in d.elems for p in split_path(e)], d.wrap, d.S)
    return s if changed(raw, arr(s.svg())) <= 60 else d

def units(doc):
    """Visible elements, the smallest merged into their nearest neighbour until at most MAXU units remain."""
    def box(u): B = [doc.elems[i].bbox() for i in u]; return min(b[0] for b in B), min(b[1] for b in B), max(b[2] for b in B), max(b[3] for b in B)
    def area(u): b = box(u); return (b[2] - b[0]) * (b[3] - b[1])
    def mid(u): b = box(u); return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    U = [[i] for i in range(len(doc.elems))]; full = arr(doc.svg()); ink = max(changed(full, np.full_like(full, 255)), 1); every = set(range(len(U)))
    shown = [u for u in U if changed(full, arr(doc.svg(every - set(u)))) >= .005 * ink]   # parts whose removal can be seen
    if not shown: return U[:1]
    for u in [u for u in U if u not in shown]: min(shown, key=lambda v: np.linalg.norm(mid(v) - mid(u))).extend(u)
    U = shown
    while len(U) > MAXU:
        s = U.pop(min(range(len(U)), key=lambda k: area(U[k]))); U[min(range(len(U)), key=lambda k: np.linalg.norm(mid(U[k]) - mid(s)))] += s
    return U

# ---- stage assignment -------------------------------------------------------------------------------------------------------------------
PROMPT = """A finished SVG drawing was described as: "{q}"

The first image is the finished drawing. It is made of {n} parts. Each following image shows one part in red over a faded copy of the drawing.

Assign every part to one of {stages} build-up stages, numbered 0 to {top}.
Stage 0 is the CORE SHAPE: the central body or main silhouette that the rest is built on. Never only peripheral parts.
Each later stage adds parts that make the subject easier to recognise or more complete: main features first, then finer details, peripheral elements and small colour accents.
Keep parts of one object together and both members of a symmetric pair in the same stage.
Every part id from 0 to {last} appears exactly once, and every stage has at least one part.
Answer with one JSON object only: {{"stages": [[ids of stage 0], [ids of stage 1], ...]}}"""

def highlight(doc, u):
    faded = re.sub(r"(<svg[^>]*>)(.*)</svg>", r'\1<g opacity="0.25">\2</g></svg>', doc.svg(), flags=re.S)
    red = "".join(Elem(re.sub(r'\s*(fill|fill-opacity|opacity|stroke)="[^"]*"', "", doc.elems[i].attrs) + ' fill="#ff0000"', doc.elems[i].cmds, doc.elems[i].transform).svg(doc.dec) for i in u)
    return render_png(faded.replace("</svg>", red + "</svg>"), 320)

def plan(doc, U, instruction):
    n = len(U); K = 3 if n >= 4 else n - 1
    content = [{"type": "text", "text": "Finished drawing:"}, b64(doc.render(640))]
    for i, u in enumerate(U): content += [{"type": "text", "text": f"Part {i}:"}, b64(highlight(doc, u))]
    content.append({"type": "text", "text": PROMPT.format(q=instruction, n=n, stages=K + 1, top=K, last=n - 1)})
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": 700, "temperature": 0, "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False}}
    j = requests.post("http://127.0.0.1:8098/v1/chat/completions", json=body, timeout=900).json(); txt = j["choices"][0]["message"]["content"]
    seen = set(); S = []
    for s in json.loads(txt[txt.index("{"): txt.rindex("}") + 1])["stages"][: K + 1]:
        ids = [i for i in s if isinstance(i, int) and 0 <= i < n and i not in seen]; seen.update(ids)
        if ids: S.append(ids)
    S[-1] += [i for i in range(n) if i not in seen]; return S

def cumulate(doc, U, S):
    """Stages -> cumulative element sets; a step that changes less than 3% of the final ink is merged into the next one."""
    white = np.full_like(arr(doc.svg()), 255); ink = max(changed(arr(doc.svg()), white), 1); have = set(); sets = []
    for s in S:
        have |= {i for k in s for i in U[k]}; sets.append(set(have))
    while len(sets) > 1 and changed(arr(doc.svg(sets[0])), white) < .15 * ink: sets.pop(0)   # the core must be clearly visible
    keep = [sets[0]]
    for s in sets[1:]:
        if changed(arr(doc.svg(s)), arr(doc.svg(keep[-1]))) >= 0.03 * ink: keep.append(s)
    keep[-1] = sets[-1]; return keep, ink

# ---- noise ------------------------------------------------------------------------------------------------------------------------------
def shape(kind, rng, cx, cy, w, col):
    p = lambda dx, dy: [cx + dx * w, cy + dy * w]
    if kind == "polygon":
        m = rng.randint(3, 7); pts = [p(.5 * np.cos(t) * rng.uniform(.4, 1.1), .5 * np.sin(t) * rng.uniform(.4, 1.1)) for t in sorted(rng.uniform(0, 6.283) for _ in range(m))]
        cmds = [["M", pts[0]]] + [["L", q] for q in pts[1:]]
    elif kind == "stroke":
        m = rng.randint(3, 5); line = [(-.5 + i / (m - 1), rng.uniform(-.3, .3)) for i in range(m)]; t = rng.uniform(.06, .12)
        pts = [p(x, y - t / 2) for x, y in line] + [p(x, y + t / 2) for x, y in reversed(line)]; cmds = [["M", pts[0]]] + [["L", q] for q in pts[1:]]
    elif kind == "fragments":
        cmds = []
        for _ in range(rng.randint(5, 9)):
            x, y, r = rng.uniform(-.6, .6), rng.uniform(-.6, .6), rng.uniform(.08, .18); cmds += [["M", p(x, y - r)], ["L", p(x + r * .7, y)], ["L", p(x, y + r)], ["L", p(x - r * .7, y)], ["Z", []]]
    else:   # blob (held out from training)
        m = 6; R = [rng.uniform(.3, .6) for _ in range(m)]; P = [(R[i] * np.cos(6.283 * i / m), R[i] * np.sin(6.283 * i / m)) for i in range(m)]; cmds = [["M", p(*P[0])]]
        for i in range(m):
            a, b, c, d = P[i - 1], P[i], P[(i + 1) % m], P[(i + 2) % m]
            cmds.append(["C", p(b[0] + (c[0] - a[0]) / 6, b[1] + (c[1] - a[1]) / 6) + p(c[0] - (d[0] - b[0]) / 6, c[1] - (d[1] - b[1]) / 6) + p(*c)])
    return Elem(f'fill="{col}"', cmds + [["Z", []]], "")

def moved(e, rng, cx, cy, w, col):
    x0, y0, x1, y1 = e.bbox(); s = w / max(x1 - x0, y1 - y0, 1e-3)
    t = f"translate({cx:.1f} {cy:.1f}) rotate({rng.uniform(25, 335):.0f}) scale({s:.3f}) translate({-(x0 + x1) / 2:.1f} {-(y0 + y1) / 2:.1f}) " + e.transform
    return Elem(f'fill="{col}"', e.cmds, t)

def noisy(doc, core, targets, source, donors, rng):
    """Nested noise levels on the core: pieces are added until the changed ink reaches each target."""
    base = arr(doc.svg(core)); white = np.full_like(base, 255); ys, xs = np.nonzero(np.abs(arr(doc.svg()) - white).sum(-1) > 30); k = doc.S / 256
    x0, x1, y0, y1 = xs.min() * k, xs.max() * k, ys.min() * k, ys.max() * k; pad = .12 * doc.S
    cols = [c for c in (re.search(r'fill="([^"]*)"', e.attrs) for e in doc.elems) if c for c in [c.group(1)] if c.lower() not in ("none", "#fff", "#ffffff", "white")] or ["#000000"]
    head, tail = [], []; out = []; cur = 0; later = [i for i in range(len(doc.elems)) if i not in core] or list(range(len(doc.elems)))
    build = lambda h, t: doc.head + "".join(e.svg(doc.dec) for e in h) + "".join(doc.elems[i].svg(doc.dec) for i in sorted(core)) + "".join(e.svg(doc.dec) for e in t) + "</svg>"
    for target in targets:
        size = .28 * max(x1 - x0, y1 - y0)
        for _ in range(60):
            if cur >= .95 * target: break
            cx, cy = rng.uniform(max(x0 - pad, 0), min(x1 + pad, doc.S)), rng.uniform(max(y0 - pad, 0), min(y1 + pad, doc.S)); col = rng.choice(cols); w = size * rng.uniform(.6, 1.3)
            if source == "self": e = moved(doc.elems[rng.choice(later)], rng, cx, cy, w, col)
            elif source == "other": e = moved(rng.choice(donors), rng, cx, cy, w, col)
            else: e = shape(source, rng, cx, cy, w, col)
            h, t = (head + [e], tail) if rng.random() < .25 else (head, tail + [e]); now = changed(arr(build(h, t)), base)
            if now > 1.3 * target: size *= .7; continue
            if now - cur < .02 * target: size = min(size * 1.25, .6 * doc.S); continue
            head, tail, cur = h, t, now
        if cur < .7 * target: return None
        out.append((build(head, tail), cur))
    return out

# ---- stages -----------------------------------------------------------------------------------------------------------------------------
def drawings(a):
    R = [json.loads(l) for f in (ROOT / "data/ruler/full/drawings.jsonl", OUT / "extra.jsonl") if f.exists() for l in open(f)]
    te = [r for r in R if r["split"] == "test"][: a.limit_test or None]; tr = [r for r in R if r["split"] == "train"][: a.limit_train or None]; return te + tr, R

def donors_from(R, rng):
    out = []
    for r in rng.sample([r for r in R if r["split"] == "train"], 60):
        try: out += [p for e in Doc.parse(r["svg"]).elems for p in split_path(e)][:6]
        except Exception: pass
    return out

def one(r, idx, donors):
    rng = random.Random(r["id"]); rec = {"pid": r["id"], "split": r["split"]}; t0 = time.time()
    doc = load(r["svg"])
    if doc is None: return {**rec, "skip": "parser mismatch"}
    U = units(doc)
    if len(U) < 2: return {**rec, "skip": "single shape"}
    S = plan(doc, U, r["instruction"]); t1 = time.time(); sets, ink = cumulate(doc, U, S)
    if len(sets) < 2: return {**rec, "skip": "no visible step"}
    base = arr(doc.svg(sets[0])); deltas = [changed(arr(doc.svg(s)), base) for s in sets[1:]]
    targets = [max(d, .08 * (k + 1) * ink) for k, d in enumerate(deltas)]
    kinds = ["self", "other", "synthetic"] + ([HELD] if r["split"] == "test" else []); source = kinds[idx % len(kinds)]
    if source == "synthetic": source = SYN[(idx // 3) % 3]
    for src in (source, "fragments"):
        neg = noisy(doc, sets[0], targets, src, donors, rng)
        if neg: source = src; break
    if not neg: return {**rec, "skip": "noise did not reach the ink target"}
    d = OUT / "png" / r["id"]; d.mkdir(parents=True, exist_ok=True); levels = []
    for lv, svg, delta in [(-k, neg[k - 1][0], neg[k - 1][1]) for k in range(len(neg), 0, -1)] + [(0, doc.svg(sets[0]), 0)] + [(k, doc.svg(sets[k]), deltas[k - 1]) for k in range(1, len(sets))]:
        (d / f"L{lv}.png").write_bytes(render_png(svg, 1000)); (d / f"L{lv}.svg").write_text(svg); levels.append({"level": lv, "changed": round(delta / ink, 3)})
    return {**rec, "source": source, "n_units": len(U), "levels": levels, "plan_s": round(t1 - t0, 1), "total_s": round(time.time() - t0, 1)}

def build(a):
    P, R = drawings(a); donors = donors_from(R, random.Random(1)); f = OUT / "series.jsonl"; done = {json.loads(l)["pid"] for l in open(f)} if f.exists() else set()
    jobs = [(r, i) for i, r in enumerate(P) if r["id"] not in done]; print("series todo", len(jobs), flush=True); t0 = time.time(); n = 0
    def safe(j):
        try: return one(j[0], j[1], donors)
        except Exception as e: return {"pid": j[0]["id"], "split": j[0]["split"], "error": str(e)[:200]}
    with cf.ThreadPoolExecutor(2) as ex, f.open("a") as fh:
        for rec in ex.map(safe, jobs):
            n += 1
            if "error" in rec: print("  error", rec["error"], flush=True); continue   # not written: retried on the next run
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            if n % 20 == 0 or len(jobs) <= 20: print(f"  {n}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)

def grade(a):
    """27B P(yes) on concept readability for every image (teacher score, used for ties and as a baseline)."""
    from ruler_eval_pairjudge import ask_27b
    R = {r["id"]: r for r in drawings(a)[1]}; f = OUT / "grade.jsonl"; done = {json.loads(l)["pid"] for l in open(f)} if f.exists() else set()
    S = [s for s in map(json.loads, open(OUT / "series.jsonl")) if "levels" in s and s["pid"] not in done]; print("grade todo", len(S), flush=True); t0 = time.time()
    with cf.ThreadPoolExecutor(2) as ex, f.open("a") as fh:
        for i, s in enumerate(S):
            r = R[s["pid"]]; p = list(ex.map(lambda l: ask_27b((OUT / "png" / s["pid"] / f"L{l['level']}.png").read_bytes(), r["instruction"], r["items"][0]), s["levels"]))
            fh.write(json.dumps({"pid": s["pid"], "p": p}) + "\n"); fh.flush()
            if (i + 1) % 50 == 0: print(f"  {i + 1}/{len(S)} {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["build", "grade"]); ap.add_argument("--limit-train", type=int, default=0); ap.add_argument("--limit-test", type=int, default=0); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); {"build": build, "grade": grade}[a.stage](a)
