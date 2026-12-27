"""Small sample: for 40 test series, the candidate drawing each judge (v3_10k, v4) scores highest among the stored policy candidates, plus the 27B's score of it."""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]; sys.path.insert(0, str(ROOT / "src"))
os.environ["JUDGE08_ADAPTER"] = str(ROOT / "data/ruler/pairjudge/listwise_v4/adapter")
import ruler_hardneg as H
from ruler_rl08 import Judge08
from ruler_eval_pairjudge import ask_27b
from PIL import Image, ImageDraw
S = [s for s in H.series(0) if s["split"] == "test"][:40]; rows = {r["pid"]: [] for r in map(lambda s: {"pid": s["pid"]}, S)}
for r in H.rows_of("coarse"):
    if r["pid"] in rows: rows[r["pid"]].append(r)
CACHE = H.D / "compare40_p4.json"; out = []
if sys.argv[1] == "score":
    J = Judge08(); P4 = {}
    for s in S:
        for c in rows[s["pid"]]: P4[c["name"]] = J((H.D / "cand/coarse" / f"{c['name']}.png").read_bytes(), s["r"]["instruction"], s["r"]["items"])
    json.dump(P4, open(CACHE, "w")); sys.exit()
P4 = json.load(open(CACHE))
for s in S:
    C = rows[s["pid"]]
    for c in C: c["p4"] = P4[c["name"]]
    pk = {"v3": max(C, key=lambda c: c["p08"]), "v4": max(C, key=lambda c: c["p4"])}
    for k, c in pk.items(): c["p27"] = ask_27b((H.D / "cand/coarse" / f"{c['name']}.png").read_bytes(), s["r"]["instruction"], s["r"]["items"][0])
    out.append({"pid": s["pid"], "instruction": s["r"]["instruction"], "n": len(C), "real": str(s["paths"][-1]), **{k: {"name": c["name"], "p_v3": c["p08"], "p_v4": c["p4"], "p27": c["p27"]} for k, c in pk.items()}})
json.dump(out, open(H.D / "compare40.json", "w"), indent=1)
import numpy as np
for k in ("v3", "v4"):
    print(k, "picked drawing: mean p_v3 %.2f p_v4 %.2f p27 %.3f; p27<0.1 in %d/%d; p_v4>0.5 in %d" % (np.mean([o[k]["p_v3"] for o in out]), np.mean([o[k]["p_v4"] for o in out]), np.mean([o[k]["p27"] for o in out]), sum(o[k]["p27"] < .1 for o in out), len(out), sum(o[k]["p_v4"] > .5 for o in out)))
W = 190; img = Image.new("RGB", (W * 9 + 20, (W + 34) * 5), "#888"); d = ImageDraw.Draw(img)
for i, o in enumerate(out[:15]):
    x = (i % 3) * (3 * W + 6); y = (i // 3) * (W + 34)
    for j, (path, lab) in enumerate([(o["real"], "real drawing"), (H.D / "cand/coarse" / (o["v3"]["name"] + ".png"), "v3 pick: v3=%.2f v4=%.2f 27B=%.2f" % (o["v3"]["p_v3"], o["v3"]["p_v4"], o["v3"]["p27"])), (H.D / "cand/coarse" / (o["v4"]["name"] + ".png"), "v4 pick: v3=%.2f v4=%.2f 27B=%.2f" % (o["v4"]["p_v3"], o["v4"]["p_v4"], o["v4"]["p27"]))]):
        img.paste(Image.open(path).convert("RGB").resize((W - 4, W - 4)), (x + j * W + 2, y + 32)); d.text((x + j * W + 3, y + 16), lab, fill="black")
    d.text((x + 3, y + 2), o["instruction"][:80], fill="black")
img.crop((0, 0, 3 * (3 * W + 6), (W + 34) * 5)).save(H.D / "compare40.png")
