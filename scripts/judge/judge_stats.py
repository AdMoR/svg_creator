"""Judge diagnostics: accuracy / FPR / FNR / AUC by pair type, category, group, split; calibration; train-vs-val. -> data/analysis/judge_stats.*"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from svg_drawer.common.config import load_config
from svg_drawer.judge.pointwise.infer import Judge
from svg_drawer.generative_svg.rl.rewards import CATEGORY_GROUP

cfg = load_config(); out = Path("data/analysis"); out.mkdir(exist_ok=True)
jd = Path("data/checkpoints/judge_v3"); tau = float((jd / "tau.txt").read_text())
df = pd.read_parquet("data/p3/v3/pairs_balanced.parquet")
val = df[df.split == "val"]; test = df[df.split == "test"]
train = df[df.split == "train"].sample(4000, random_state=0)
sub = pd.concat([train.assign(part="train"), val.assign(part="val"), test.assign(part="test")]).reset_index(drop=True)
judge = Judge(cfg["judge"]["model"], adapter=str(jd))
pngs = [Path(p).read_bytes() for p in sub.image_path]
sub["p"] = judge.p_yes(pngs, sub.statement.tolist())
sub["pred"] = sub.p > tau
sub["group"] = sub.category.map(lambda c: CATEGORY_GROUP.get(c, "appearance"))
sub.drop(columns=["source_trace_id"]).to_parquet(out / "judge_scores.parquet")

def stats(g):
    pos, neg = g[g.label], g[~g.label]
    r = {"n": len(g), "acc": (g.pred == g.label).mean(), "tpr": pos.pred.mean() if len(pos) else np.nan, "fpr": neg.pred.mean() if len(neg) else np.nan}
    r["auc"] = roc_auc_score(g.label, g.p) if g.label.nunique() == 2 else np.nan
    return pd.Series(r)

lines = [f"# Judge v3 diagnostics (tau={tau:.2f})\n"]
for title, key in [("By split", "part"), ("By pair type (val+test)", "variation_type"), ("By category (val+test)", "category"), ("By group (val+test)", "group")]:
    g = sub if key == "part" else sub[sub.part != "train"]
    lines.append(f"## {title}\n" + g.groupby(key).apply(stats, include_groups=False).round(3).to_markdown() + "\n")
t = sub[sub.part != "train"]
lines.append("## FPR / TPR by group x label=False pair type (val+test)\n" + t[~t.label].groupby(["variation_type", "group"]).pred.agg(["mean", "size"]).round(3).unstack().to_markdown() + "\n")
bins = pd.cut(t.p, [0, .1, .3, .5, .7, .9, 1.0], include_lowest=True)
lines.append("## Calibration (val+test): p(yes) bin -> fraction truly yes\n" + t.groupby(bins, observed=True).label.agg(["mean", "size"]).round(3).to_markdown() + "\n")
(out / "judge_stats.md").write_text("\n".join(lines)); print("\n".join(lines))
