"""Data for the site's home page (the GRPO + custom judge story) -> lib/story.json.
Reads data/judge_loop/initial/ (eval_loop_metrics.py) and data/judge_loop/initial/site_extra.json (figure_loop_initial.py: example ladders, all judges)."""
import base64
import collections
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from svg_drawer.judge.experiment.gate import GATE_DIR  # noqa: E402

D = ROOT / "data/judge_loop/initial"
JUDGES = ["untrained", "v3_10k", "v4", "big_v6"]
LABEL = {"untrained": "Untrained 0.8B", "v3_10k": "Ladder judge (v3_10k)", "v4": "+ hard negatives (v4)", "big_v6": "6x data (big_v6)"}
COLOR = {"untrained": "#868e96", "v3_10k": "#4c6ef5", "v4": "#f08c00", "big_v6": "#ae3ec9", "27b": "#2f9e44"}


def thumb(path, size=180):
    im = Image.open(path).convert("RGB"); im.thumbnail((size, size)); b = io.BytesIO(); im.save(b, "WEBP", quality=80)
    return "data:image/webp;base64," + base64.b64encode(b.getvalue()).decode()


def main():
    S = json.loads((D / "summary.json").read_text()); L = json.loads((D / "site_extra.json").read_text())
    G = {j: {g["name"]: g for g in json.loads((D / f"{j}.json").read_text())["gate"]} for j in JUDGES}
    rows = {json.loads(l)["name"]: json.loads(l) for l in open(GATE_DIR / "rows.jsonl")}
    names = list(G["untrained"]); p27 = {n: G["untrained"][n]["p27"] for n in names}

    # ---- caveat: what the ladder judge likes on real policy drawings
    v3 = G["v3_10k"]; hi = [n for n in names if v3[n]["p08"] > .8]
    fav = sorted(names, key=lambda n: -v3[n]["p08"]); seen, favs = set(), []
    for n in fav:                                     # one per prompt, 12 drawings
        rid = n.rsplit("_", 1)[0]
        if rid in seen: continue
        seen.add(rid); favs.append(n)
        if len(favs) == 12: break
    caveat = {"n": len(names), "mean_p27": float(np.mean(list(p27.values()))), "n_hi": len(hi), "hi_rejected": float(np.mean([p27[n] < .1 for n in hi])),
              "mean_p08": {j: float(np.mean([G[j][n]["p08"] for n in names])) for j in JUDGES},
              "favourites": [{"img": thumb(GATE_DIR / f"{n}.png"), "instruction": rows[n]["instruction"], "p08": v3[n]["p08"], "p27": p27[n]} for n in favs]}

    # ---- preferred drawing per prompt, per judge
    by = collections.defaultdict(list)
    for n in names: by[n.rsplit("_", 1)[0]].append(n)
    groups = {rid: ns for rid, ns in by.items() if len(ns) >= 2}
    pick = {j: {rid: max(ns, key=lambda n: G[j][n]["p08"]) for rid, ns in groups.items()} for j in JUDGES}
    pick["27b"] = {rid: max(ns, key=lambda n: p27[n]) for rid, ns in groups.items()}
    mean_pick = {j: float(np.mean([p27[pick[j][r]] for r in groups])) for j in pick}
    mean_pick["random"] = float(np.mean([np.mean([p27[n] for n in ns]) for ns in groups.values()]))
    hit = {j: float(np.mean([pick[j][r] == pick["27b"][r] for r in groups])) for j in JUDGES}
    # prompts for the grid: the 27B clearly prefers one drawing (best >= .15 and >= .1 above the second), one per instruction, 10 rows
    cand = []
    for rid, ns in groups.items():
        s = sorted((p27[n] for n in ns), reverse=True)
        if s[0] >= .15 and s[0] - s[1] >= .1: cand.append((s[0], rid))
    cand = [rid for _, rid in sorted(cand, reverse=True)][:10]
    grid = []
    for rid in cand:
        ns = sorted(groups[rid], key=lambda n: -p27[n])
        grid.append({"instruction": rows[ns[0]]["instruction"], "group": rows[ns[0]].get("group", ""),
                     "drawings": [{"name": n, "img": thumb(GATE_DIR / f"{n}.png", 150), "p27": p27[n], "p08": {j: G[j][n]["p08"] for j in JUDGES}} for n in ns],
                     "pick": {j: pick[j][rid] for j in ["27b"] + JUDGES}})

    # ---- near ties among the separated pairs
    ties = {}
    for j in JUDGES:
        pr = [(a, b) for ns in groups.values() for i, a in enumerate(ns) for b in ns[i + 1:] if abs(p27[a] - p27[b]) >= .1]
        ties[j] = {"pairs": len(pr), "near_ties": sum(abs(G[j][a]["p08"] - G[j][b]["p08"]) < .01 for a, b in pr)}

    out = {"labels": LABEL, "colors": COLOR, "judges": JUDGES, "metrics": {j: S[j] for j in JUDGES}, "all_judges": L["all_judges"], "ladders": L["ladders"],
           "caveat": caveat, "grid": grid, "mean_pick": mean_pick, "hit_rate": hit, "n_prompts": len(groups), "ties": ties}
    (ROOT / "lib/story.json").write_text(json.dumps(out))
    print({k: round(v, 3) for k, v in mean_pick.items()}, {k: round(v, 2) for k, v in hit.items()}, "grid rows", len(grid), "hi", len(hi), round(caveat["hi_rejected"], 2))


if __name__ == "__main__":
    main()
