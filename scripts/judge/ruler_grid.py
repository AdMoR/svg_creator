"""Grid search + 10 follow-up experiments for the judge (ruler_train_listwise5.py), proxy budget: 500 train series, 2 epochs, S measured on val + half of the policy-drawing gate.
Stage 1: half-fraction factorial over lr x LoRA rank x margin size x margin weight (weight level = product of the other three signs) + a no-margin control + a centre point = 10 runs.
Stage 2: 10 greedy experiments, each one change from the best config so far (kept if S improves by > .002); directions for lr / margin size / margin weight / rank come from the stage-1 main effects.
usage: ruler_grid.py [--dry]"""
import itertools, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; G = ROOT / "data/ruler/grid"
BASE = {"lr": 5e-5, "rank": 32, "margin": .6, "w_margin": 2., "cap": .15, "top": .9, "w_hard": 1., "dropout": .05, "size": 1000, "accum": 4}


def run(name, cfg, dry):
    f = G / name / "result.json"
    if not f.exists():
        if dry: return {"S": 0.5, "name": name}
        (G / name).mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(ROOT / "scripts/judge/ruler_train_listwise5.py"), "--name", name] + [x for k, v in cfg.items() for x in (f"--{k.replace('_', '-')}", str(v))]
        with open(G / name / "train.log", "w") as lg: rc = subprocess.run(cmd, stdout=lg, stderr=subprocess.STDOUT).returncode
        if rc or not f.exists(): print(f"FAILED {name} (rc {rc}), see {G / name / 'train.log'}", flush=True); return {"S": -1, "name": name}
    r = json.load(open(f)); print(f"RESULT {name} S={r['S']} terms={json.dumps(r['S_terms'])} {r['seconds']}s", flush=True); return r


def main(dry):
    G.mkdir(parents=True, exist_ok=True); res = {}
    for i, (a, b, c) in enumerate(itertools.product((-1, 1), repeat=3)):
        d = a * b * c; cfg = {**BASE, "lr": 1e-4 if a > 0 else 3e-5, "rank": 64 if b > 0 else 16, "margin": .7 if c > 0 else .4, "w_margin": 3. if d > 0 else 1.}
        res[f"g{i}"] = (cfg, (a, b, c, d), run(f"g{i}", cfg, dry))
    res["ctrl_nomargin"] = ({**BASE, "w_margin": 0.}, None, run("ctrl_nomargin", {**BASE, "w_margin": 0.}, dry))
    res["center"] = ({**BASE, "margin": .55}, None, run("center", {**BASE, "margin": .55}, dry))
    fac = [v for v in res.values() if v[1]]; eff = {}
    for j, k in enumerate(("lr", "rank", "margin", "w_margin")):
        hi = [v[2]["S"] for v in fac if v[1][j] > 0]; lo = [v[2]["S"] for v in fac if v[1][j] < 0]; eff[k] = sum(hi) / len(hi) - sum(lo) / len(lo)
    print("MAIN EFFECTS on S (high level minus low level, aliased with 3-way interactions):", json.dumps({k: round(v, 4) for k, v in eff.items()}), flush=True)
    bn = max(res, key=lambda n: res[n][2]["S"]); best, bS = res[bn][0], res[bn][2]["S"]; print(f"GRID BEST {bn} S={bS}", flush=True)
    moves = [("lr", lambda c: {"lr": c["lr"] * (1.6 if eff["lr"] > 0 else .6)}), ("margin", lambda c: {"margin": min(.8, max(.2, c["margin"] + (.1 if eff["margin"] > 0 else -.1)))}),
             ("w_margin", lambda c: {"w_margin": 2. if c["w_margin"] == 0 else c["w_margin"] * (2 if eff["w_margin"] > 0 else .5)}), ("rank", lambda c: {"rank": int(min(128, max(8, c["rank"] * (2 if eff["rank"] > 0 else .5))))}),
             ("cap", lambda c: {"cap": .10 if c["cap"] > .12 else .15}), ("top", lambda c: {"top": .95 if c["top"] < .93 else .9}), ("w_hard", lambda c: {"w_hard": 2. if c["w_hard"] < 1.5 else 1.}),
             ("dropout", lambda c: {"dropout": .15 if c["dropout"] < .1 else .05}), ("size", lambda c: {"size": 672 if c["size"] > 700 else 1000}), ("accum", lambda c: {"accum": 2 if c["accum"] > 2 else 4})]
    log = []
    for n, (key, mv) in enumerate(moves, 1):
        cfg = {**best, **mv(best)}; name = f"x{n}_{key}"; r = run(name, cfg, dry); kept = r["S"] > bS + .002
        log.append({"exp": name, "change": {k: cfg[k] for k in mv(best)}, "S": r["S"], "kept": kept})
        if kept: best, bS = cfg, r["S"]
        print(f"EXTRA {name} change={json.dumps(log[-1]['change'])} S={r['S']} {'KEPT' if kept else 'dropped'} best now {bS}", flush=True)
    summary = {"grid": {n: {"S": v[2]["S"], "config": v[0]} for n, v in res.items()}, "main_effects": eff, "extras": log, "best_config": best, "best_S": bS}
    if not dry: (G / "summary.json").write_text(json.dumps(summary, indent=1))
    print("SUMMARY", json.dumps({"best_S": bS, "best_config": best}), flush=True)


if __name__ == "__main__": main("--dry" in sys.argv)
