"""Contact sheet of positives and their six harness negatives for a builder. usage: ruler_harness_sheet.py <builder> <out.png> [first-prompt-index n-prompts]"""
import sys, json
from pathlib import Path
from PIL import Image, ImageDraw
ROOT = Path(__file__).resolve().parents[2]; b, out = sys.argv[1], sys.argv[2]; s0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0; n = int(sys.argv[4]) if len(sys.argv) > 4 else 6
J = [json.loads(l) for l in open(ROOT / "data/ruler/paper_eval.jsonl")]; order = [r["id"] for r in J[:100][:50] + J[100:][:50]]; ins = {r["id"]: r["instruction"] for r in J}
d = ROOT / f"data/ruler/harness_{b}"; E = {(json.loads(l)["pid"], json.loads(l)["item"]): json.loads(l) for l in open(d / "episodes.jsonl")}
names = ["positive", "1 concept", "2 components", "3 silhouette", "4 composition", "5 rendering", "6 style"]; W = 170; sel = [order[i] for i in range(s0, 100, max(1, 100 // n))][:n]
sheet = Image.new("RGB", (7 * W, len(sel) * (W + 16)), "white"); dr = ImageDraw.Draw(sheet)
for r, pid in enumerate(sel):
    for c in range(7):
        x, y = c * W, r * (W + 16); path = ROOT / f"data/ruler/harness_pos/{pid}.png" if c == 0 else d / "png" / f"{pid}_i{c}.png"; e = E.get((pid, c))
        lab = names[c] if c == 0 else names[c] + ("" if e and e["accepted"] else " (none)")
        dr.text((x + 2, y + 1), lab, fill=(0, 0, 0))
        if path.exists(): sheet.paste(Image.open(path).convert("RGB").resize((W, W)), (x, y + 14))
sheet.save(out)
