"""Initial loop-metric results: figure for the log (ruler/figures/loop_initial.png) and site data with thumbnails (data/judge_loop/initial/site_extra.json, read by build_site_story.py).
Reads data/judge_loop/initial/ (scripts/judge/eval_loop_metrics.py)."""
import base64
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from svg_drawer.dataset.mix.series import load_series  # noqa: E402
from svg_drawer.judge.experiment.gate import GATE_DIR  # noqa: E402

D = ROOT / "data/judge_loop/initial"; JUDGES = ["untrained", "v3_10k", "v4", "big_v6"]
LABEL = {"untrained": "untrained 0.8B", "v3_10k": "v3_10k (ladders)", "v4": "v4 (+ hard negatives)", "big_v6": "big_v6 (6x data)"}
COL = {"untrained": "#868e96", "v3_10k": "#4c6ef5", "v4": "#f08c00", "big_v6": "#ae3ec9"}
INK, MUTED = "#1f2328", "#59636e"


def thumb(path_or_bytes, size=150):
    im = Image.open(io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes).convert("RGB"); im.thumbnail((size, size))
    b = io.BytesIO(); im.save(b, "WEBP", quality=80); return "data:image/webp;base64," + base64.b64encode(b.getvalue()).decode()


def main():
    S = json.loads((D / "summary.json").read_text()); R = {j: json.loads((D / f"{j}.json").read_text()) for j in JUDGES}
    _, test = load_series(min_positive=3, with_hard_negatives=False, with_policy_positives=False); T = {s.pid: s for s in test}
    gate = {g["name"]: g["p27"] for g in R["untrained"]["gate"]}; p08 = {j: {g["name"]: g["p08"] for g in R[j]["gate"]} for j in JUDGES}

    # ---- example ladders: 3 test ladders of different length, fixed choice
    pids = [l["pid"] for l in R["untrained"]["ladders"]]
    ex_l = [pids[i] for i in (3, 27, 51)]
    ladders = []
    for pid in ex_l:
        s = T[pid]; lv = [(l, im) for l, im in zip(s.levels, s.images) if l >= 0]
        sc = {j: {int(k): v for k, v in next(x for x in R[j]["ladders"] if x["pid"] == pid)["p"].items()} for j in JUDGES}
        ladders.append({"instruction": s.rubric["instruction"], "concept": s.rubric["items"][0]["title"], "levels": [l for l, _ in lv],
                        "imgs": [thumb(im, 120) for _, im in lv], "scores": {j: [sc[j][l] for l, _ in lv] for j in JUDGES}})
    # ---- example policy drawings: the 6 the 27B likes most + each trained judge's 3 favourites
    top27 = sorted(gate, key=lambda n: -gate[n])[:6]; fav = []
    for j in ("untrained", "v3_10k", "v4", "big_v6"):
        fav += [n for n in sorted(gate, key=lambda n: -p08[j][n]) if n not in top27 and n not in fav][:3]
    rows = {json.loads(l)["name"]: json.loads(l) for l in open(GATE_DIR / "rows.jsonl")}
    pol = [{"name": n, "why": "27B top" if n in top27 else "judge favourite", "instruction": rows[n]["instruction"], "img": thumb((GATE_DIR / f"{n}.png").read_bytes(), 150),
            "p27": gate[n], "p08": {j: p08[j][n] for j in JUDGES}} for n in top27 + fav]
    GROUP = lambda n: "main" if n in JUDGES else "loss grid (500 series, 2 epochs)" if n.startswith("lg_") else "earlier ladder runs"
    allj = sorted(({"id": n, "group": GROUP(n), "passes": bool(r["m1_description_auc"] >= .9 and r["m2_order"] >= .9), **{k: v for k, v in r.items() if not isinstance(v, (dict,))}}
                   for n, r in S.items()), key=lambda r: -r["m3a_within_prompt"])
    site = {"judges": [{"id": j, "label": LABEL[j], "color": COL[j], **S[j]} for j in JUDGES], "all_judges": allj, "ladders": ladders, "policy": pol,
            "gate_stats": {"n": len(gate), "mean_p27": float(np.mean(list(gate.values()))), "share_below_05": float(np.mean([v < .05 for v in gate.values()])),
                           "n_ge_05": int(sum(v >= .5 for v in gate.values()))},
            "scatter": {j: [[round(gate[n], 4), round(p08[j][n], 4)] for n in gate] for j in JUDGES}}
    (ROOT / "data/judge_loop/initial/site_extra.json").write_text(json.dumps(site))

    # ---- figure
    fig = plt.figure(figsize=(16, 14.5), dpi=110); gs = fig.add_gridspec(3, 4, height_ratios=[1, 1.15, 1.25], hspace=.85, wspace=.3)
    for k, (key, title, ci, line) in enumerate([("m1_description_auc", "M1 description AUC (hard)", "m1_ci", .9), ("m2_order", "M2 null-ladder order (hard)", "m2_order_ci", .9),
                                                 ("m3a_within_prompt", "M3a within-prompt agreement (objective)", "m3a_ci", .5), ("m3b_best_of_n_gain", "M3b best-of-4 gain", "m3b_ci", None)]):
        ax = fig.add_subplot(gs[0, k]); v = [S[j][key] for j in JUDGES]; lo = [S[j][ci][0] for j in JUDGES]; hi = [S[j][ci][1] for j in JUDGES]
        ax.bar(range(4), v, color=[COL[j] for j in JUDGES], width=.6, yerr=[np.subtract(v, lo), np.subtract(hi, v)], capsize=3, ecolor=MUTED)
        for i, x in enumerate(v): ax.text(i, x + .02, f"{x:.2f}", ha="center", fontsize=8, color=INK)
        if line: ax.axhline(line, color=MUTED, ls="--", lw=1); ax.text(-.4, line - .06, "bar .90" if line > .5 else "chance .5", fontsize=6.5, color=MUTED)
        ax.set_xticks(range(4)); ax.set_xticklabels([j.replace("_", "\n") for j in JUDGES], fontsize=7.5); ax.set_ylim(min(0, min(lo) - .05), 1.08)
        ax.set_title(title, fontsize=9, color=INK, loc="left");
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    # null ladders
    for k, L in enumerate(ladders):
        ax = fig.add_subplot(gs[1, k]) if k < 3 else None
        x = np.arange(len(L["levels"]))
        for j in JUDGES: ax.plot(x, L["scores"][j], "-o", color=COL[j], lw=2, ms=4, label=LABEL[j])
        ax.axhspan(.4, .6, color="#f1f3f5", zorder=0); ax.set_ylim(-.03, 1.03); ax.set_xticks(x); ax.set_xticklabels(["null"] + [f"+{l}" for l in L["levels"][1:]], fontsize=7)
        ax.set_title("null ladder: " + L["concept"].replace(" Concept Readability", "")[:40], fontsize=8.5, loc="left", color=INK)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for i, im in enumerate(L["imgs"]):
            a2 = ax.inset_axes([i / len(x) + .01, -.42, 1 / len(x) - .02, .3]); a2.imshow(Image.open(io.BytesIO(base64.b64decode(im.split(",")[1])))); a2.axis("off")
    ax = fig.add_subplot(gs[1, 3]); ax.axis("off"); [ax.plot([], [], "-o", color=COL[j], label=LABEL[j]) for j in JUDGES]
    ax.legend(loc="center", fontsize=8.5, frameon=False, title="judge", title_fontsize=9); ax.text(.5, .12, "grey band: 0.4-0.6, the acceptable end values", ha="center", fontsize=7.5, color=MUTED, transform=ax.transAxes)
    # scatter
    for k, j in enumerate(JUDGES):
        ax = fig.add_subplot(gs[2, k]); xy = np.array(site["scatter"][j]); ax.scatter(xy[:, 0], xy[:, 1], s=9, color=COL[j], alpha=.55, edgecolor="none")
        ax.set_xlim(-.02, 1); ax.set_ylim(-.02, 1.02); ax.set_xlabel("p27 (27B)", fontsize=8); ax.set_ylabel("p08 (judge)", fontsize=8) if k == 0 else None
        ax.set_title(f"{LABEL[j]}\nM3a {S[j]['m3a_within_prompt']:.2f} · global Spearman {S[j]['m3_spearman']:.2f} (diag.)", fontsize=8.5, loc="left", color=INK)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.suptitle(f"Initial results on the new metrics: legacy test (78 paper ladders) and generation 0 policy drawings ({len(gate)} coarse_v1 drawings, 86% with p27 < .05)",
                 fontsize=11, color=INK, x=.02, ha="left", fontweight="bold")
    fig.savefig(ROOT / "ruler/figures/loop_initial.png", bbox_inches="tight", facecolor="white"); print("ok")


if __name__ == "__main__":
    main()
