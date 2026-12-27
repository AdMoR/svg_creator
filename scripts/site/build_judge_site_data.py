"""lib/judging.json for the /judging page: metrics of the judge comparison, training curves (MLflow), examples.
Re-run after new results: PYTHONPATH=src .venv/bin/python scripts/site/build_judge_site_data.py"""
import base64, io, json, glob
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from svg_drawer.judge.compare.common import CMP, load_samples, ROOT

JUDGES = {  # key: (label, family, one-line description)
    "v8": ("v8 baseline", "base", "Existing judge: image + one statement, 0.8B, trained on earlier data"),
    "listzs_img": ("list, image (no training)", "idea1", "Idea 1 format with the v8 weights, never trained on it"),
    "listzs_code": ("list, image+code (no training)", "idea1", "Same, plus SVG code in the prompt"),
    "item_base": ("item, no variants", "idea2", "v8 + more data, negatives = other drawings + chaos only (control)"),
    "item_var": ("item + variants", "idea2", "Control data + Qwen4 variant negatives, BCE loss"),
    "item_con": ("item + variants + contrastive", "idea2", "Idea 2: variants + pairwise contrastive loss"),
    "list_img": ("list, image", "idea1", "Idea 1: image + whole rubric in one pass, trained"),
    "list_code": ("list, image+code", "idea1", "Idea 1: image + SVG code + whole rubric, trained"),
    "q4_desc": ("Qwen4 description", "idea3", "Idea 3: Qwen4 describes image+code, rubric matched on the text only"),
    "q4_direct": ("Qwen4 direct", "idea3", "Qwen4-35B sees image + rubric (zero-shot reference)"),
}
KEYS = ["auc_items", "bal_acc", "auc_ref_vs_foreign", "auc_ref_vs_chaos", "paired_acc_ref_vs_var", "auc_ref_vs_var", "hscore_ref", "hscore_var", "hscore_foreign", "hscore_gap_ref_minus_var", "hscore_rank_acc_ref_gt_var"]

def b64(path, size=200):
    im = Image.open(path).convert("RGB"); im.thumbnail((size, size)); b = io.BytesIO(); im.save(b, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

I = pd.read_parquet(CMP / "images_test.parquet"); L = pd.read_parquet(CMP / "labels_test.parquet"); S = load_samples().set_index("seed_id")
grades = {Path(f).stem.replace("test_", ""): pd.read_parquet(f) for f in glob.glob(str(CMP / "grades/test_*.parquet"))}
sets = []
TAGS = [("test500_cheap", "Full test split (500 samples), judges that run on every image"),
        ("test150_with_qwen4", "Same images for every judge, Qwen4 included (first 150 samples)"),
        ("test35_cheap", "First run: 35 samples, judges that run on every image"),
        ("test_first_with_qwen4", "First run: Qwen4 judges and the others on the images they all graded")]
for tag, title in TAGS:
    f = CMP / f"metrics_{tag}.csv"; mf = CMP / f"metrics_{tag}.meta.json"
    if not f.exists() or not mf.exists(): continue
    M = pd.read_csv(f, index_col=0); meta = json.load(open(mf)); js = [j for j in M.index if j in JUDGES]
    sets.append({"tag": tag, "title": title, **{k: meta[k] for k in ("n_samples", "n_images", "n_pairs", "kinds")}, "judges": js,
                 "metrics": {j: {k: (None if k not in M.columns or pd.isna(M.loc[j, k]) else float(M.loc[j, k])) for k in KEYS} for j in js}})
if not sets:
    raise SystemExit("no metrics csv")

# ---- training curves from MLflow
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5000"); cl = mlflow.MlflowClient()
exp = cl.get_experiment_by_name("judge_cmp/training"); train = []
if exp:
    for r in cl.search_runs([exp.experiment_id]):
        name = r.info.run_name
        if name not in JUDGES.keys() and name.replace("judge_", "") not in JUDGES: continue
        key = name.replace("judge_", ""); h = cl.get_metric_history(r.info.run_id, "train_loss")
        train.append({"judge": key, "steps": [m.step for m in sorted(h, key=lambda m: m.step)], "loss": [m.value for m in sorted(h, key=lambda m: m.step)],
                      "epoch_loss": [m.value for m in sorted(cl.get_metric_history(r.info.run_id, "epoch_loss"), key=lambda m: m.step)],
                      "params": {k: r.data.params.get(k) for k in ("n_images", "n_rows", "n_pairs", "n_replay", "epochs", "lr")}})

# ---- benchmark anatomy + examples
def row_p(iid, idx):
    return {j: (None if (g := grades[j][(grades[j].image_id == iid) & (grades[j].item_idx == idx)]).empty else round(float(g.p.iloc[0]), 2)) for j in grades if j in JUDGES}
js_all = [j for j in sets[0]["judges"] if j in grades and not j.startswith("q4")]
vars_ = I[I.kind == "var"].copy(); ex = []
for r in vars_.itertuples():
    ref = f"{r.seed_id}_ref"
    pr, pv = row_p(ref, r.target), row_p(r.image_id, r.target)
    ds = [pr[j] - pv[j] for j in js_all if pr.get(j) is not None and pv.get(j) is not None]
    if len(ds) == len(js_all): ex.append((float(np.std(ds)), float(np.mean(ds)), r, pr, pv))
ex.sort(key=lambda x: -x[0]); picked = ex[:4] + [e for e in ex if e[1] > 0.5][-4:]  # 4 most disputed + 4 clear cases
seen, examples = set(), []
for _, _, r, pr, pv in picked:
    if r.image_id in seen: continue
    seen.add(r.image_id); row = S.loc[r.seed_id]
    examples.append({"seed": r.seed_id, "prompt": row.instruction, "statement": row.statements[r.target], "what": r.what, "ref_img": b64(CMP / "png" / f"{r.seed_id}_ref.png"), "var_img": b64(r.png), "p_ref": pr, "p_var": pv})
s0 = I[(I.kind == "var") & I.seed_id.isin(I[I.kind == "foreign"].seed_id)].iloc[0]
anat = {k: b64(CMP / "png" / f"{s0.seed_id}_{k}.png") for k in ("ref", "chaos", "for")}; anat["var"] = b64(s0.png)
anat |= {"prompt": S.loc[s0.seed_id].instruction, "statement": S.loc[s0.seed_id].statements[s0.target], "what": s0.what}
# Qwen4 description example
desc = {}
for l in (CMP / "qwen4/desc_test.jsonl").open():
    o = json.loads(l)
    if o["key"] == "hr0412_ref" and o.get("desc"):
        sid = "hr0412"; desc = {"img": b64(CMP / "png/hr0412_ref.png"), "prompt": S.loc[sid].instruction, "tree": [{"level": int(i["level"]), "text": i["text"]} for i in o["desc"]]}
out = {"judges": {k: {"label": v[0], "family": v[1], "desc": v[2]} for k, v in JUDGES.items()}, "sets": sets, "train": train, "examples": examples, "anatomy": anat, "desc_example": desc}
(ROOT / "lib/judging.json").write_text(json.dumps(out)); print("sets", [(s["tag"], s["n_samples"], s["n_pairs"]) for s in sets], "train", len(train), "examples", len(examples), "desc", bool(desc))
