"""Loss-balance grid + 10 follow-ups for the judge (ruler_train_listwise7.py); proxy budget: 500 train series, 2 epochs; S from val + half of the policy-drawing gate.
Stage 1: 2^(5-2) fractional factorial (8 runs) over  A=natural-positive hinge weight w_nat {1,4}, B=ranking weight w_rank {.5,2}, C=negative keep ratio q_neg {.5,1},
         D=hard-negative keep ratio q_hard {.5,1} (= A*B sign), E=ColorSVG share {.25,.75} (= A*C sign); + control (current best config: w_nat 0, all ratios 1, share .5) + centre point = 10 runs.
Stage 2: 10 greedy single changes from the best config so far (new sub-losses first); kept if S improves by > .002.
usage: ruler_grid7.py [--dry]"""
import itertools, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; G = ROOT / "data/ruler/lossgrid"
BASE = {"w_nat": 0., "w_rank": 1., "q_neg": 1., "q_hard": 1., "csvg_frac": .5, "w_mism": 0., "w_recol": 0., "w_adj": 0., "nat_min": .8, "q_prim": 1., "q_mid": 1., "w_hard": 1., "w_cal": 1., "cap": .15}

def run(name, cfg, dry):
    f = G / name / "result.json"
    if not f.exists():
        if dry: return {"S": 0.5, "name": name}
        (G / name).mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(ROOT / "scripts/judge/ruler_train_listwise7.py"), "--name", name] + [x for k, v in cfg.items() for x in (f"--{k.replace('_', '-')}", str(v))]
        with open(G / name / "train.log", "w") as lg: rc = subprocess.run(cmd, stdout=lg, stderr=subprocess.STDOUT).returncode
        if rc or not f.exists(): print(f"FAILED {name} (rc {rc}), see {G / name / 'train.log'}", flush=True); return {"S": -1, "name": name}
    r = json.load(open(f)); print(f"RESULT {name} S={r['S']} terms={json.dumps(r['S_terms'])} {r['seconds']}s", flush=True); return r

def main(dry):
    G.mkdir(parents=True, exist_ok=True); res = {}
    for i, (a, b, c) in enumerate(itertools.product((-1, 1), repeat=3)):
        s = (a, b, c, a * b, a * c)   # A B C D=AB E=AC
        cfg = {**BASE, "w_nat": 4. if a > 0 else 1., "w_rank": 2. if b > 0 else .5, "q_neg": 1. if c > 0 else .5, "q_hard": 1. if a * b > 0 else .5, "csvg_frac": .75 if a * c > 0 else .25}
        res[f"g{i}"] = (cfg, s, run(f"g{i}", cfg, dry))
    res["ctrl_current"] = (dict(BASE), None, run("ctrl_current", dict(BASE), dry))
    cc = {**BASE, "w_nat": 2., "q_neg": .75, "q_hard": .75}; res["center"] = (cc, None, run("center", cc, dry))
    fac = [v for v in res.values() if v[1]]; eff = {}
    for j, k in enumerate(("w_nat", "w_rank", "q_neg", "q_hard", "csvg_frac")):
        hi = [v[2]["S"] for v in fac if v[1][j] > 0]; lo = [v[2]["S"] for v in fac if v[1][j] < 0]; eff[k] = sum(hi) / len(hi) - sum(lo) / len(lo)
    print("MAIN EFFECTS on S (high minus low level; resolution III: aliased with 2-factor interactions):", json.dumps({k: round(v, 4) for k, v in eff.items()}), flush=True)
    bn = max(res, key=lambda n: res[n][2]["S"]); best, bS = dict(res[bn][0]), res[bn][2]["S"]; print(f"GRID BEST {bn} S={bS}", flush=True)
    moves = [("w_mism", lambda c: {"w_mism": 1.}), ("w_recol", lambda c: {"w_recol": 1.}), ("w_adj", lambda c: {"w_adj": 1.}), ("w_mism2", lambda c: {"w_mism": 3. if c["w_mism"] > 0 else .5}),
             ("nat_min", lambda c: {"w_nat": max(c["w_nat"], 2.), "nat_min": .9 if c["nat_min"] < .85 else .7}), ("q_prim", lambda c: {"q_prim": .5}), ("q_mid", lambda c: {"q_mid": .5}),
             ("w_hard", lambda c: {"w_hard": 2. if c["w_hard"] < 1.5 else 1.}), ("w_cal", lambda c: {"w_cal": .5 if c["w_cal"] > .7 else 1.}), ("cap", lambda c: {"cap": .10 if c["cap"] > .12 else .15})]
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
