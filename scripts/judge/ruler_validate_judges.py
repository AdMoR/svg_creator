"""Rubric validation by different VLM judges on the paper's own data (hangyuran/RULER).
The paper keeps a rubric only if its ideal SVG (gt_code) gets R >= 0.9 from Qwen3-VL-8B (App. B; 96% pass). Here the same test is run by other judges:
 conditions: own = reference render + its own rubric ; other = same render + another prompt's rubric (control, should score lower)
 judges: q08 (Qwen3.5-0.8B, vLLM, needs GPU) | q27 (Qwen3.8-27B llama.cpp server on :8098) | ds (DeepSeek V4.1 Flash via OpenRouter)
usage: ruler_validate_judges.py <run|report> [judge] [--n 100]    results in data/ruler/validate/<judge>.jsonl"""
import sys, os, json, base64, argparse, threading, concurrent.futures as cf, time
from pathlib import Path
import numpy as np, pandas as pd, requests
from svg_drawer.generative_svg.rl.ruler_judge import rubric_text as _rt, parse_json, aggregate, is_blank, WEIGHTS, AXES
from svg_drawer.common.seeds.render import render_png
ROOT = Path(__file__).resolve().parents[2]; ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("judge", nargs="?"); ap.add_argument("--n", type=int, default=100); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--size", type=int, default=512); a = ap.parse_args()
V = ROOT / ("data/ruler/validate_paper" if a.size == 512 else f"data/ruler/validate_paper_{a.size}"); V.mkdir(parents=True, exist_ok=True)

# RULER paper, Appendix H.2 (verbatim, arXiv 2609.25270). {rubric_items_formatted} is not specified in the paper: title, weight, description, scoring guide per item.
JUDGE_PROMPT = """You are an expert visual evaluator for a text-to-SVG generation task. You will evaluate a rendered image produced from SVG code.
Inputs.
You are given the user prompt, the candidate image, and a rubric with several evaluation items.
User prompt: {user_prompt}
Rubric: {rubric_items_formatted}
Evaluate the candidate image separately for each rubric item.
Evaluation Rules.
1. Strictly Follow the Rubric.
The rubric is the complete evaluation standard. Do not introduce requirements that are not stated in the current rubric item. Base your judgment only on visible evidence in the image. Do not guess intent.
2. Continuous Band Scoring.
Each rubric item includes a scoring guide defining continuous score bands, such as 0.9\u20131.0 or 0.4\u20130.6. First, map the visible evidence to the correct score band. Then, assign a precise decimal value that reflects the exact execution quality within that tier. Do not default to high scores just because the image is not blank or broadly recognizable.
3. Score Calibration.
Scores of 0.9\u20131.0 are reserved for near-perfect satisfaction with no visible weakness. Scores of 0.7\u20130.8 mean strong but not exceptional. Scores of 0.45\u20130.6 indicate mediocre satisfaction: the image partially satisfies the item but has obvious limitations. Scores of 0.2\u20130.4 indicate weak or flawed evidence. Scores of 0.0\u20130.15 indicate absent, contradicted, or failed evidence. Do not inflate scores. \u201cNot blank\u201d and \u201croughly recognizable\u201d do not justify scores above 0.6.
4. Independent Scoring.
Score each rubric item independently. Do not let the score of one item affect the score of any other item.
Output Format.
Return only a valid JSON object. Write the reason before the satisfaction score.
{{
 "items": [
  {{
   "item_index": 1,
   "title": "Item Title",
   "reason": "Briefly evaluate the visible evidence against the scoring guide.",
   "satisfaction": 0.0
  }}
 ]
}}"""
def rubric_text(items):
    return "\n".join(f"{i + 1}. {x['title']} (weight {WEIGHTS[i]})\n   Description: {x['description']}\n   Scoring guide: {x['guide']}" for i, x in enumerate(items))

def jobs():
    J = [json.loads(l) for l in open(ROOT / "data/ruler/paper_eval.jsonl")]; gt = {}
    for f in ("RULER_Icon_19k.parquet", "RULER_Illustration_11k.parquet"):
        d = pd.read_parquet(ROOT / "data/ruler_paper" / f)
        for e, r in zip(d.extra_info, d.reward_model): gt[e["id"]] = r["ground_truth"]["gt_code"]
    h = a.n // 2; rows = J[:100][:h] + J[100:][:h]; out = []
    for i, r in enumerate(rows):
        png = render_png(gt[r["id"]], a.size)
        if not png or is_blank(png): continue
        o = rows[(i + 7) % len(rows)]
        out += [{"key": f"{r['id']}|own", "png": png, "q": r["instruction"], "items": r["items"], "src": r["source"]},
                {"key": f"{r['id']}|other", "png": png, "q": o["instruction"], "items": o["items"], "src": r["source"]}]
    return out

def body(j, extra=None):
    b64 = base64.b64encode(j["png"]).decode()
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}, {"type": "text", "text": JUDGE_PROMPT.format(user_prompt=j["q"], rubric_items_formatted=rubric_text(j["items"]))}]}]

def parse(txt):
    try:
        o = parse_json(txt); o = o["items"] if isinstance(o, dict) else o   # a bare list is accepted (the 0.8B often drops the wrapper)
        s = [float(x["satisfaction"]) for x in o]
        return s if len(s) == 6 else None
    except Exception: return None

def save(f, rows):
    with f.open("a") as fh:
        for r in rows: fh.write(json.dumps(r) + "\n")

MODELS = {"q08": "Qwen/Qwen3.5-0.8B", "q3vl": "Qwen/Qwen3-VL-8B-Instruct"}; KW = {"q08": {"gpu_memory_utilization": 0.5}, "q3vl": {"gpu_memory_utilization": 0.9, "cpu_offload_gb": 3, "quantization": "fp8", "kv_cache_dtype": "fp8", "enforce_eager": True}}
def run(judge):
    out = V / f"{judge}.jsonl"; done = {json.loads(l)["key"] for l in out.open()} if out.exists() else set()
    J = [j for j in jobs() if j["key"] not in done]; print(judge, "todo", len(J), flush=True)
    if judge == "q08":
        from vllm import LLM, SamplingParams
        llm = LLM(MODELS[judge], **KW[judge], max_model_len=6500, dtype="bfloat16", max_num_seqs=8, limit_mm_per_prompt={"image": 1})
        res = llm.chat([body(j) for j in J], SamplingParams(temperature=0, max_tokens=1200), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        txt = [r.outputs[0].text for r in res]
    else:
        def call(j):
            for t in range(3):
                try:
                    if judge in ("q27", "q3vl"):
                        r = requests.post(f"http://127.0.0.1:{8098 if judge == 'q27' else 8099}/v1/chat/completions", json={"messages": body(j), "temperature": 0, "max_tokens": 1200, "chat_template_kwargs": {"enable_thinking": False}}, timeout=600)
                    else:
                        r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]}, timeout=300,
                                          json={"model": "deepseek/deepseek-v4.1-flash-1017", "messages": body(j), "max_tokens": 1200, "temperature": 0, "reasoning": {"effort": "none", "exclude": True}, "response_format": {"type": "json_object"}})
                    t_ = r.json()["choices"][0]["message"]["content"]
                    if parse(t_): return t_
                except Exception as e: t_ = f"ERR {e}"
                time.sleep(2 * (t + 1))
            return t_
        with cf.ThreadPoolExecutor(a.workers) as ex: txt = list(ex.map(call, J))
    save(out, [{"key": j["key"], "s": parse(t), "raw": t} for j, t in zip(J, txt)])

def auc(pos, neg):
    p, n = np.asarray(pos), np.asarray(neg); return float(((p[:, None] > n[None]).sum() + .5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))

def report():
    from scipy.stats import spearmanr
    names = ["q3vl", "q08", "q27", "ds"]; D = {n: {json.loads(l)["key"]: {**json.loads(l), "s": parse(json.loads(l)["raw"])} for l in (V / f"{n}.jsonl").open()} for n in names if (V / f"{n}.jsonl").exists()}
    names = list(D); lines = ["| judge | parse ok | R own | R other | AUC own>other | own R>=0.9 (paper filter) | own R>=0.7 | item-mean own | item-mean other |", "|---|---|---|---|---|---|---|---|---|"]; R = {}
    for n in names:
        d = D[n]; own = {k.split("|")[0]: v["s"] for k, v in d.items() if k.endswith("|own")}; oth = {k.split("|")[0]: v["s"] for k, v in d.items() if k.endswith("|other")}
        ok = sorted(k for k in own if own[k] and oth.get(k)); R[n] = {k: (aggregate(own[k]), aggregate(oth[k]), own[k], oth[k]) for k in ok}
        ro = np.array([R[n][k][0] for k in ok]); rt = np.array([R[n][k][1] for k in ok]); itm = np.array([R[n][k][2] for k in ok]); itt = np.array([R[n][k][3] for k in ok])
        lines.append(f"| {n} | {len(ok)}/{len(own)} | {ro.mean():.3f} | {rt.mean():.3f} | {auc(ro, rt):.3f} | {(ro >= .9).mean():.0%} | {(ro >= .7).mean():.0%} | {itm.mean():.3f} | {itt.mean():.3f} |")
    lines += ["", "Agreement between judges on the same (image, rubric) own pairs:", "| pair | n | Spearman R | item Spearman | item agree @0.5 | Cohen kappa @0.5 |", "|---|---|---|---|---|---|"]
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            ks = sorted(set(R[x]) & set(R[y]))
            if len(ks) < 5: continue
            rx = [R[x][k][0] for k in ks]; ry = [R[y][k][0] for k in ks]; ix = np.concatenate([R[x][k][2] for k in ks]); iy = np.concatenate([R[y][k][2] for k in ks])
            bx, by = ix >= .5, iy >= .5; po = (bx == by).mean(); pe = bx.mean() * by.mean() + (1 - bx.mean()) * (1 - by.mean()); kap = (po - pe) / (1 - pe) if pe < 1 else float("nan")
            lines.append(f"| {x} vs {y} | {len(ks)} | {spearmanr(rx, ry)[0]:.2f} | {spearmanr(ix, iy)[0]:.2f} | {po:.0%} | {kap:.2f} |")
    lines += ["", "Mean item score on own rubric by axis item (reference render):", "| judge | " + " | ".join(f"{i + 1} {AXES[i][:8]}" for i in range(6)) + " |", "|---|" + "---|" * 6]
    for n in names: lines.append(f"| {n} | " + " | ".join(f"{np.mean([v[2][i] for v in R[n].values()]):.2f}" for i in range(6)) + " |")
    lines += ["", "Share of own-rubric items validated (score >= 0.5) / fully validated rubrics (all 6 >= 0.5):"]
    for n in names:
        it = np.array([v[2] for v in R[n].values()]); lines.append(f"- {n}: items {np.mean(it >= .5):.0%}, rubrics {np.mean((it >= .5).all(1)):.0%}")
    (V / "report.md").write_text("\n".join(lines)); print("\n".join(lines))

if __name__ == "__main__":
    run(a.judge) if a.stage == "run" else report()
