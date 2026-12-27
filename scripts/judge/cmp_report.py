"""Metrics + MLflow logging of all judges on the same benchmark samples.
usage: cmp_report.py <split> <judge> [<judge> ...]
Experiment judge_cmp/eval: one run per judge (metrics + per-item table with images) and one run `compare` with a wide table
(one row per image x item, a p(yes) column per judge) plus an HTML gallery to browse the same samples across judges."""
import sys, io, base64, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import mlflow
from PIL import Image
from svg_drawer.judge.compare.common import *

split, judges = sys.argv[1], sys.argv[2:]
import os; TAG = os.environ.get("TAG", split)
I = pd.read_parquet(CMP / f"images_{split}.parquet"); L = pd.read_parquet(CMP / f"labels_{split}.parquet")
S = load_samples().set_index("seed_id")
G = {j: pd.read_parquet(CMP / "grades" / f"{split}_{j}.parquet").rename(columns={"p": f"p_{j}"}) for j in judges}
W = L.copy()
for j, g in G.items(): W = W.merge(g, on=["image_id", "item_idx"], how="left")
# common image set = images every judge graded
common = set(W.image_id)
for j in judges: common &= set(G[j].image_id)
Wc = W[W.image_id.isin(common)]
print(len(common), "common images;", {j: G[j].image_id.nunique() for j in judges})

def auc(y, p): return float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan")
def paired(a, b):  # share of pairs with a > b (ties 0.5)
    a, b = np.asarray(a), np.asarray(b); return float(((a > b) + 0.5 * (a == b)).mean()) if len(a) else float("nan")

def hier(pass_, parents):
    c = []
    for ok, p in zip(pass_, parents): c.append(bool(ok) and (p < 0 or c[p]))
    return float(np.mean(c))

def img_scores(df, col, tau=0.5):
    out = {}
    for iid, g in df.groupby("image_id"):
        g = g.sort_values("item_idx"); out[iid] = hier((g[col] > tau).tolist(), g.parent.tolist())
    return pd.Series(out)

def metrics(j, df):
    col = f"p_{j}"; m = {}; lab = df[df.label >= 0]
    m["auc_items"] = auc(lab.label, lab[col])
    m["bal_acc"] = float(np.mean([(lab[lab.label == v][col] > 0.5).mean() if v == 1 else (lab[lab.label == v][col] <= 0.5).mean() for v in (0, 1)]))
    for kind in ("foreign", "chaos"):
        d = lab[lab.kind.isin(["ref", kind])]
        if (d.kind == kind).any(): m[f"auc_ref_vs_{kind}"] = auc(d.label, d[col])
    # paired: same statement, reference image vs its Qwen4 variation (target + descendants of target)
    ref = df[df.kind == "ref"].set_index(["seed_id", "item_idx"])[col]
    v = df[(df.kind == "var") & (df.label == 0)]
    if len(v):
        r = ref.reindex(list(zip(v.seed_id, v.item_idx))).values; ok = ~np.isnan(r) & ~v[col].isna().values
        m["paired_acc_ref_vs_var"] = paired(r[ok], v[col].values[ok]); m["auc_ref_vs_var"] = auc(np.r_[np.ones(ok.sum()), np.zeros(ok.sum())], np.r_[r[ok], v[col].values[ok]])
        tg = v[v.item_idx.isin(v.groupby("image_id").item_idx.min())]
    sc = img_scores(df, col); k = df.drop_duplicates("image_id").set_index("image_id").kind
    for kind in ("ref", "var", "foreign", "chaos"):
        s = sc[k.reindex(sc.index) == kind]
        if len(s): m[f"hscore_{kind}"] = float(s.mean())
    refs = df[df.kind == "ref"].drop_duplicates("image_id"); vv = df[df.kind == "var"].drop_duplicates("image_id")
    if len(vv):
        d = [sc[f"{s}_ref"] - sc[i] for i, s in zip(vv.image_id, vv.seed_id) if f"{s}_ref" in sc.index and i in sc.index]
        m["hscore_gap_ref_minus_var"] = float(np.mean(d)); m["hscore_rank_acc_ref_gt_var"] = float(np.mean([x > 0 for x in d]))
    return m

def thumb(path, size=160):
    im = Image.open(path).convert("RGB"); im.thumbnail((size, size)); return im

mlflow.set_tracking_uri("http://127.0.0.1:5000"); mlflow.set_experiment("judge_cmp/eval")
allm = {}
for j in judges:
    m = metrics(j, Wc[Wc[f"p_{j}"].notna() | True]); allm[j] = m
    print(j, {k: round(v, 3) for k, v in m.items()})
    with mlflow.start_run(run_name=f"{j}_{TAG}"):
        mlflow.log_params({"judge": j, "split": split, "n_images": len(common), "n_samples": Wc.seed_id.nunique()})
        mlflow.log_metrics({k: v for k, v in m.items() if v == v})
        t = Wc.merge(I[["image_id", "png", "what", "target"]], on="image_id")
        t = t.assign(image=[mlflow.Image(thumb(p)) for p in t.png], p_yes=t[f"p_{j}"], verdict=np.where(t[f"p_{j}"] > 0.5, "yes", "no"))
        t["correct"] = np.where(t.label < 0, "n/a", np.where((t.label == 1) == (t.p_yes > 0.5), "ok", "WRONG"))
        mlflow.log_table(t[["image", "image_id", "kind", "level", "statement", "label", "p_yes", "verdict", "correct", "what"]], "item_grades.json")
        mlflow.log_dict({"judge": j, **m}, "metrics.json")

# ---- comparison run: same samples, all judges side by side
def col_html(p, tau=0.5):
    if p != p: return '<td class="na">-</td>'
    c = "#2e9d4f" if p > tau else "#c0392b"; return f'<td style="background:{c}22;color:{c}"><b>{p:.2f}</b></td>'
rows = []
for sid in sorted(Wc.seed_id.unique()):
    d = Wc[Wc.seed_id == sid]; imgs = I[(I.seed_id == sid) & I.image_id.isin(common)]
    cards = ""
    for im in imgs.itertuples():
        b = io.BytesIO(); thumb(im.png, 200).save(b, "PNG"); u = base64.b64encode(b.getvalue()).decode()
        g = d[d.image_id == im.image_id].sort_values("item_idx")
        tr = "".join(f'<tr><td class="lv{r.level}">{"&nbsp;" * 3 * (r.level - 1)}{r.statement}</td><td class="lab">{ {1: "TRUE", 0: "FALSE", -1: "?"}[int(r.label)] }</td>' + "".join(col_html(getattr(r, f"p_{j}")) for j in judges) + "</tr>" for r in g.itertuples())
        what = f"<br><i>{im.what}</i>" if im.what else ""
        cards += f'<div class="card"><div class="im"><img src="data:image/png;base64,{u}"><br><b>{im.kind}</b>{what}</div><table><tr><th>statement</th><th>label</th>' + "".join(f"<th>{j}</th>" for j in judges) + f"</tr>{tr}</table></div>"
    rows.append(f'<h3>{sid}: {S.loc[sid].instruction}</h3>{cards}')
html = "<html><head><meta charset='utf-8'><style>body{font-family:sans-serif;font-size:12px}.card{display:flex;gap:10px;margin:6px 0;border-bottom:1px solid #ddd;padding-bottom:6px}.im{width:210px}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:2px 5px}.lab{font-weight:bold}.lv2{color:#333}.lv3{color:#666}</style></head><body><h2>Judge comparison on the same samples (p(yes), green = yes)</h2>" + "".join(rows) + "</body></html>"
with mlflow.start_run(run_name=f"compare_{TAG}"):
    mlflow.log_params({"judges": ",".join(judges), "split": split, "n_images": len(common)})
    for j, m in allm.items(): mlflow.log_metrics({f"{j}/{k}": v for k, v in m.items() if v == v})
    t = Wc.merge(I[["image_id", "png", "what"]], on="image_id"); t["image"] = [mlflow.Image(thumb(p)) for p in t.png]
    mlflow.log_table(t[["image", "image_id", "kind", "level", "statement", "label", "what"] + [f"p_{j}" for j in judges]], "compare_items.json")
    mlflow.log_text(html, "gallery.html")
    pd.DataFrame(allm).T.to_csv(CMP / f"metrics_{TAG}.csv"); mlflow.log_artifact(str(CMP / f"metrics_{TAG}.csv"))
Ic = I[I.image_id.isin(common)]
json.dump({"n_samples": int(Ic.seed_id.nunique()), "n_images": len(common), "n_pairs": int(((Wc.kind == "var") & (Wc.label == 0)).sum()), "kinds": Ic.kind.value_counts().to_dict(), "judges": judges}, open(CMP / f"metrics_{TAG}.meta.json", "w"))
print(pd.DataFrame(allm).T.round(3).to_string())
