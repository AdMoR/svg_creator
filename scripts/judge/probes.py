"""Synthetic probes with exact ground truth: scenes of coloured shapes on a 3x3 grid; true/false statements by construction.
Stages: gen | teacher | haiku | judge | report. Measures where each verifier (27B teacher, Haiku, judge v3) is wrong."""
import random, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

A = Path("data/analysis/probes"); F = A / "probes.parquet"
COL = {"red": "#e02424", "blue": "#2563eb", "green": "#16a34a", "yellow": "#facc15", "purple": "#9333ea", "orange": "#f97316", "black": "#111111"}
BG = {"white": "#ffffff", "light gray": "#d9d9d9", "light blue": "#cfe6ff"}
TYPES = ["circle", "square", "triangle"]
ROWN, COLN = ["upper", "middle", "lower"], ["left", "center", "right"]


def svg_of(bg, shapes):
    p = [f'<rect width="99" height="99" fill="{BG[bg]}"/>']
    for t, c, (r, k) in shapes:
        cx, cy = 17 + k * 33, 17 + r * 33
        if t == "circle": p.append(f'<circle cx="{cx}" cy="{cy}" r="12" fill="{COL[c]}"/>')
        elif t == "square": p.append(f'<rect x="{cx-11}" y="{cy-11}" width="22" height="22" fill="{COL[c]}"/>')
        else: p.append(f'<polygon points="{cx},{cy-13} {cx+13},{cy+11} {cx-13},{cy+11}" fill="{COL[c]}"/>')
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 99 99">' + "".join(p) + "</svg>"


def gen(n_scenes=160, seed=0, outdir=None, save=True):
    A_ = Path(outdir) if outdir else A; A_.mkdir(parents=True, exist_ok=True)
    from svg_drawer.common.seeds.render import Renderer
    rng = random.Random(seed); rend = Renderer(4); rows = []
    for si in range(n_scenes):
        n = rng.randint(2, 5); cells = rng.sample([(r, k) for r in range(3) for k in range(3)], n)
        combos = rng.sample([(t, c) for t in TYPES for c in COL], n)
        shapes = [(t, c, cell) for (t, c), cell in zip(combos, cells)]; bg = rng.choice(list(BG))
        png = rend.render(svg_of(bg, shapes)); path = A_ / f"s{si}.png"; path.write_bytes(png)
        def add(cat, stmt, label): rows.append(dict(scene=si, image_path=str(path), category=cat, statement=stmt, label=label, n_shapes=n))
        name = lambda s: f"{s[1]} {s[0]}"
        for s in rng.sample(shapes, min(2, n)):
            add("object", f"There is a {name(s)}.", True)
            other = rng.choice([c for c in COL if (s[0], c) not in [(x[0], x[1]) for x in shapes]]); add("object", f"There is a {other} {s[0]}.", False)
            cs = sum(1 for x in shapes if x[0] == s[0] and x[2][1] == s[2][1]) == 1
            ref = f"The {s[0]} on the {COLN[s[2][1]]} side" if cs else f"The {name(s)}"
            if cs:
                add("color", f"{ref} is {s[1]}.", True); add("color", f"{ref} is {rng.choice([c for c in COL if c != s[1]])}.", False)
        tcount = {t: sum(1 for x in shapes if x[0] == t) for t in TYPES}; t = rng.choice(TYPES)
        add("count", f"There are exactly {tcount[t]} {t}{'s' if tcount[t] != 1 else ''}.", True)
        wrong = rng.choice([v for v in (tcount[t] - 1, tcount[t] + 1) if 0 <= v <= 6]); add("count", f"There are exactly {wrong} {t}{'s' if wrong != 1 else ''}.", False)
        add("count", f"There are {n} shapes in total.", True); add("count", f"There are {n + 1} shapes in total.", False)
        s = rng.choice(shapes); r, k = s[2]
        add("position", f"The {name(s)} is in the {'left' if k == 0 else 'right' if k == 2 else 'center'} column." if k != 1 else f"The {name(s)} is in the middle column.", True)
        alt = rng.choice([c for c in range(3) if c != k]); add("position", f"The {name(s)} is in the {COLN[alt] if alt != 1 else 'middle'} column.", False)
        add("position", f"The {name(s)} is in the {ROWN[r]} row.", True); add("position", f"The {name(s)} is in the {ROWN[rng.choice([x for x in range(3) if x != r])]} row.", False)
        for a, b in [(x, y) for x in shapes for y in shapes if x is not y and x[2][1] < y[2][1]][:1]:
            add("relation", f"The {name(a)} is to the left of the {name(b)}.", True); add("relation", f"The {name(b)} is to the left of the {name(a)}.", False)
        for a, b in [(x, y) for x in shapes for y in shapes if x is not y and x[2][0] < y[2][0]][:1]:
            add("relation", f"The {name(a)} is above the {name(b)}.", True); add("relation", f"The {name(b)} is above the {name(a)}.", False)
        add("background", f"The background is {bg}.", True); add("background", f"The background is {rng.choice([b for b in BG if b != bg])}.", False)
    rend.close(); df = pd.DataFrame(rows)
    if save: df.to_parquet(F); print(len(rows), df.groupby(["category", "label"]).size().unstack())
    return df


def run_verifier(stage):
    from svg_drawer.generative_svg.teacher.client import load_prompt
    df = pd.read_parquet(F); vp = load_prompt("svg.verify")
    if stage == "teacher":
        from svg_drawer.common.config import load_config
        from svg_drawer.generative_svg.teacher.client import Teacher
        tc = load_config()["teacher"]; t = Teacher(tc["base_url"], tc["model"], tc["parallel"])
    else:
        from svg_drawer.generative_svg.teacher.anthropic_client import AnthropicTeacher
        t = AnthropicTeacher(parallel=1)
    def one(r): return t.verify(Path(r.image_path).read_bytes(), r.statement, vp)
    with ThreadPoolExecutor(2 if stage == "teacher" else 12) as ex: df[stage] = list(ex.map(one, df.itertuples()))
    cur = pd.read_parquet(F); cur[stage] = df[stage].values; cur.to_parquet(F); print(stage, "acc", (df[stage] == df.label).mean())


def judge():
    from svg_drawer.common.config import load_config
    from svg_drawer.judge.pointwise.infer import Judge
    df = pd.read_parquet(F); jd = Path("data/checkpoints/judge_v3"); tau = float((jd / "tau.txt").read_text())
    j = Judge(load_config()["judge"]["model"], adapter=str(jd))
    df["judge_p"] = j.p_yes([Path(p).read_bytes() for p in df.image_path], df.statement.tolist()); df["judge"] = df.judge_p > tau
    df.to_parquet(F)


def report():
    df = pd.read_parquet(F); out = []
    for v in ["teacher", "haiku", "judge"]:
        if v not in df: continue
        df[v + "_ok"] = df[v] == df.label
        out.append(f"## {v}: accuracy {df[v+'_ok'].mean():.3f}, FPR {df[~df.label][v].mean():.3f}, FNR {1 - df[df.label][v].mean():.3f}\n" +
                   df.groupby("category").agg(n=(v + "_ok", "size"), acc=(v + "_ok", "mean")).round(3).to_markdown())
    ok = df[[c for c in df if c.endswith("_ok")]].mean().round(3)
    print("\n\n".join(out)); (A / "probe_report.md").write_text("\n\n".join(out))
    print(df.groupby(["category", "label"])[[c for c in ["teacher", "haiku", "judge"] if c in df]].mean().round(2).to_markdown())
    print(df.groupby("n_shapes")[[c for c in df if c.endswith("_ok")]].mean().round(3).to_markdown())


if __name__ == "__main__":
    {"gen": gen, "judge": judge, "report": report}.get(sys.argv[1], lambda: run_verifier(sys.argv[1]))()
