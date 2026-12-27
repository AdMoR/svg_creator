"""RULER-style judge (arXiv 2609.25270) on the judge_cmp benchmark, generator AND judge = DeepSeek V4.1 Flash via OpenRouter
(BACKEND=qwen4 for the local Qwen4 server; caches and report name carry the backend tag).
 rubric : instruction (text only) -> 6 weighted instance-aware items (3 axes x 2), JSON       [paper: Claude-Opus-4.6]
 grade  : instruction + rendered image + rubric -> per-item satisfaction in [0,1] with reason  [paper: Qwen3-VL-8B]
 report : R = sum(w_i s_i)/sum(w_i); image-level metrics next to our judges on the same images; MLflow run `ruler_q4`
Deviations from the paper: no ideal-SVG filtering of rubrics; prompts are reconstructions (Appendix H not obtained verbatim);
judge sees a 384px render, not 512px; greedy decoding.
usage: cmp_ruler.py <rubric|grade|report> [workers]"""
import sys, json, threading, concurrent.futures as cf
import numpy as np, pandas as pd
from svg_drawer.judge.compare.common import *

stage = sys.argv[1]; W = int(sys.argv[2]) if len(sys.argv) > 2 else 2
import os, time, requests
BACKEND = os.environ.get("BACKEND", "ds"); TAG = "ds" if BACKEND == "ds" else "q4"
Q = CMP / "qwen4"; RUB, GR = Q / f"ruler_{TAG}_rubric_test.jsonl", Q / f"ruler_{TAG}_grade_test.jsonl"
MODEL = "deepseek/deepseek-v4.1-flash-1017"

def llm(messages, max_tokens):
    if BACKEND != "ds": return qwen4(messages, max_tokens=max_tokens)
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "reasoning": {"effort": "none", "exclude": True},
            "response_format": {"type": "json_object"}}
    if not any(isinstance(m["content"], list) for m in messages): body["provider"] = {"only": ["sail-research"]}  # sail-research serves no image input
    for a in range(4):
        r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]}, json=body, timeout=300)
        if r.status_code == 200 and r.json().get("choices"): return r.json()["choices"][0]["message"]["content"].strip()
        time.sleep(3 * (a + 1))
    raise RuntimeError(f"openrouter {r.status_code} {r.text[:200]}")
WEIGHTS = [5, 5, 5, 4, 5, 5]
AXES = ["Semantic Fidelity", "Semantic Fidelity", "Visual Quality", "Visual Quality", "Rendering Style", "Rendering Style"]

RUBRIC_P = """You write an evaluation rubric for an SVG drawing task. Instruction given to the SVG generator:
"{q}"

Write EXACTLY 6 rubric items specific to THIS instruction, in 3 axes (2 items each):
1-2 Semantic Fidelity: does the drawing show the requested subject and its distinctive parts?
3-4 Visual Quality: silhouette / form refinement, composition and canvas use.
5-6 Rendering Style: rendering finish, style cohesion with what was requested (flat, outline, gradient, palette...).
Each item has a short title, a one-sentence description of what a good drawing shows, and a scoring guide with bands 0.9-1.0 / 0.7-0.8 / 0.4-0.6 / 0.1-0.3 / 0.0 (one short clause each).
Answer with JSON only: {{"items": [{{"title": "...", "description": "...", "guide": "0.9-1.0: ...; 0.7-0.8: ...; 0.4-0.6: ...; 0.1-0.3: ...; 0.0: ..."}}, ...6 items]}}"""
JUDGE_P = """You are a strict judge of SVG drawings. The drawing (an SVG rendered to an image) was produced for this instruction:
"{q}"

Score the image separately against each of the 6 rubric items below. For each item give a short reason (max 20 words) BEFORE the score, then a satisfaction in [0,1] following the item's guide.
Calibration: 0.9-1.0 only for near-perfect results; a render that is merely not blank or roughly recognizable does not justify more than 0.6.

RUBRIC:
{rubric}

Answer with JSON only: {{"items": [{{"item_index": 1, "title": "...", "reason": "...", "satisfaction": 0.0}}, ...6 items]}}"""

def load(f): return {json.loads(l)["key"]: json.loads(l) for l in f.open()} if f.exists() else {}
lock = threading.Lock()
def run(jobs, fn, out):
    done = load(out); jobs = [j for j in jobs if j not in done]; print(stage, "todo", len(jobs), flush=True)
    def w(k):
        try: o = fn(k)
        except Exception as e: o = {"error": str(e)}
        o["key"] = k
        with lock, out.open("a") as f: f.write(json.dumps(o) + "\n")
        print(k, "err" if "error" in o else "ok", flush=True)
    with cf.ThreadPoolExecutor(W) as ex: list(ex.map(w, jobs))

S = load_samples().set_index("seed_id")
I = pd.read_parquet(CMP / "images_test.parquet")
ids = set(q4_set())
G = I[I.seed_id.isin(ids) & (I.kind.isin(["ref", "foreign", "chaos"]) | I.image_id.str.endswith("_var0"))]

def rub_txt(items): return "\n".join(f"{i+1}. [{AXES[i]}, weight {WEIGHTS[i]}] {x['title']}: {x['description']}\n   Guide: {x['guide']}" for i, x in enumerate(items))

if stage == "rubric":
    def fn(sid):
        t = llm([{"role": "user", "content": RUBRIC_P.format(q=S.loc[sid].instruction)}], max_tokens=1100)
        o = parse_json(t); assert o and len(o["items"]) == 6, t[:200]
        return {"items": o["items"]}
    run(sorted(ids), fn, RUB)
elif stage == "grade":
    R = load(RUB)
    def fn(iid):
        r = G[G.image_id == iid].iloc[0]; rb = R[r.seed_id]["items"]
        t = llm([{"role": "user", "content": [img_part(open(r.png, "rb").read()), {"type": "text", "text": JUDGE_P.format(q=S.loc[r.seed_id].instruction, rubric=rub_txt(rb))}]}], max_tokens=900)
        o = parse_json(t); s = [float(x["satisfaction"]) for x in o["items"]]; assert len(s) == 6
        return {"s": s, "raw": t[:2500]}
    run([i for i in G.image_id if i.split("_")[0] in R and "items" in R[i.split("_")[0]]], fn, GR)
elif stage == "report":
    import mlflow
    from sklearn.metrics import roc_auc_score
    Gr = load(GR); w = np.array(WEIGHTS, float)
    rows = [{"image_id": k, "ruler": float((np.clip(o["s"], 0, 1) * w).sum() / w.sum())} for k, o in Gr.items() if "s" in o]
    Rd = pd.DataFrame(rows).merge(I[["image_id", "seed_id", "kind"]], on="image_id")
    Rd.to_parquet(CMP / "grades" / f"test_ruler_{TAG}_image.parquet")
    L = pd.read_parquet(CMP / "labels_test.parquet")
    # image-level score of the other judges: mean p(yes) over the rubric items (all judges, same images)
    judges = ["v8", "item_base", "item_var", "item_con", "list_img", "list_code", "q4_direct", "q4_desc"]
    sc = {f"ruler_{TAG}": Rd.set_index("image_id").ruler}
    for j in judges:
        g = pd.read_parquet(CMP / "grades" / f"test_{j}.parquet"); sc[j] = g.groupby("image_id").p.mean()
    def paired(a, b): a, b = np.asarray(a), np.asarray(b); return float(((a > b) + .5 * (a == b)).mean())
    out = {}
    kind = I.set_index("image_id").kind; seed = I.set_index("image_id").seed_id
    for j, s in sc.items():
        s = s[s.index.isin(Rd.image_id)]; d = pd.DataFrame({"s": s, "kind": kind.reindex(s.index), "seed": seed.reindex(s.index)})
        ref = d[d.kind == "ref"].set_index("seed").s; v = d[d.image_id.str.endswith("_var0")] if "image_id" in d else d[d.index.str.endswith("_var0")]
        m = {"n_images": len(d), "paired_ref_vs_var0": paired(ref.reindex(v.seed).values[~np.isnan(ref.reindex(v.seed).values)], v.s.values[~np.isnan(ref.reindex(v.seed).values)])}
        for k in ("foreign", "chaos"):
            x = d[d.kind.isin(["ref", k])]; m[f"auc_ref_vs_{k}"] = float(roc_auc_score(x.kind == "ref", x.s))
        out[j] = m
    M = pd.DataFrame(out).T; print(M.round(3).to_string()); M.to_csv(CMP / f"metrics_ruler_{TAG}.csv")
    mlflow.set_tracking_uri("http://127.0.0.1:5000"); mlflow.set_experiment("judge_cmp/eval")
    with mlflow.start_run(run_name=f"ruler_{TAG}"):
        mlflow.log_params({"generator": MODEL if BACKEND == "ds" else "Qwen4-35B-A3B Q4", "judge": MODEL if BACKEND == "ds" else "Qwen4-35B-A3B Q4", "weights": WEIGHTS, "n_seeds": len(ids)})
        for k, v in M.loc[f"ruler_{TAG}"].items(): mlflow.log_metric(k, float(v))
        mlflow.log_table(Rd, "ruler_scores.json"); mlflow.log_artifact(str(CMP / f"metrics_ruler_{TAG}.csv"))
