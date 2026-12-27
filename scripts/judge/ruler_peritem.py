"""Per-item binary teacher: for every (image, rubric item) ask Qwen3-VL-8B (llama.cpp server, :8099) "would this image score at least T on this criterion
(per the scoring guide)? yes/no" for T in {0.7, 0.9} and record p(yes) from the first-token logits. One worker handles all 12 questions of one image so the
server can reuse the image prefix. Sets:
  pilot    : 100 prompts of data/ruler/paper_eval.jsonl, reference render, own rubric (|own) and another prompt's rubric (|other)   [H5/H6]
  rollouts : the rendered policy rollouts of ruler_rollouts.py, own rubric                                                           [H8]
Also `paper` = the paper's H.2 score prompt (8B or DeepSeek) on the rollouts, to compare rankings.
usage: ruler_peritem.py label <pilot|rollouts> | paper <q3vl|ds> | (see ruler_peritem_report.py for the analysis)"""
import sys, os, json, base64, math, time, argparse, concurrent.futures as cf
from pathlib import Path
import pandas as pd, requests
from svg_drawer.generative_svg.rl.ruler_judge import parse_json, aggregate
from svg_drawer.generative_svg.rl.ruler_paper_prompt import PAPER_JUDGE_PROMPT, paper_rubric_text
from svg_drawer.common.seeds.render import render_png
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "data/ruler/peritem"
TS = (0.7, 0.9)
Q = """The image was drawn for this instruction: "{q}"

Criterion: {title}
Description: {description}
Scoring guide: {guide}

Question: judging only this criterion and only from what is visible, would this image score at least {t} on the criterion according to the scoring guide?
Answer with exactly one word: yes or no."""

Q_PLAIN = """The image was drawn for this instruction: "{q}"

Criterion: {title}
Description: {description}
Scoring guide: {guide}

Question: judging only this criterion and only from what is visible, does the image satisfy this criterion?
Answer with exactly one word: yes or no."""

def p_yes(resp):
    top = resp["choices"][0]["logprobs"]["content"][0]["top_logprobs"]; y = n = 0.0
    for t in top:
        w = t["token"].strip().lower(); e = math.exp(t["logprob"])
        if w == "yes": y += e
        elif w == "no": n += e
    return y / (y + n) if y + n > 0 else None

def img(png): return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}

def post(url, body, tries=3):
    for a in range(tries):
        try:
            r = requests.post(url, json=body, timeout=900).json()
            if "choices" in r: return r
        except Exception: pass
        time.sleep(2 * (a + 1))
    return None

def ask(png, q, item, t=None):
    body = {"messages": [{"role": "user", "content": [img(png), {"type": "text", "text": (Q if t else Q_PLAIN).format(q=q, title=item["title"], description=item["description"], guide=item["guide"], t=t)}]}],
            "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 20, "cache_prompt": True}
    r = post("http://127.0.0.1:8099/v1/chat/completions", body); return p_yes(r) if r else None

def gt_map():
    gt = {}
    for f in ("RULER_Icon_19k.parquet", "RULER_Illustration_11k.parquet"):
        d = pd.read_parquet(ROOT / "data/ruler_paper" / f)
        for e, r in zip(d.extra_info, d.reward_model): gt[e["id"]] = r["ground_truth"]["gt_code"]
    return gt

def jobs(which):
    J = [json.loads(l) for l in open(ROOT / "data/ruler/paper_eval.jsonl")]; byid = {r["id"]: r for r in J}
    if which == "pilot":
        gt = gt_map(); rows = J[:100][:50] + J[100:][:50]; out = []
        for i, r in enumerate(rows):
            png = render_png(gt[r["id"]], 1000)
            if not png: continue
            o = rows[(i + 7) % len(rows)]
            out += [(f"{r['id']}|own", png, r["instruction"], r["items"]), (f"{r['id']}|other", png, o["instruction"], o["items"])]
        return out
    M = [json.loads(l) for l in open(ROOT / "data/ruler/rollouts/meta.jsonl")]
    return [(m["gid"], (ROOT / "data/ruler/rollouts/png" / f"{m['gid']}.png").read_bytes(), byid[m["pid"]]["instruction"], byid[m["pid"]]["items"]) for m in M if m["rendered"]]

def run(todo, fn, out, workers):
    done = {json.loads(l)["key"] for l in out.open()} if out.exists() else set(); todo = [j for j in todo if j[0] not in done]; print(out.name, "todo", len(todo), flush=True)
    t0 = time.time(); n = 0
    with cf.ThreadPoolExecutor(workers) as ex, out.open("a") as f:
        for r in ex.map(fn, todo):
            f.write(json.dumps(r) + "\n"); f.flush(); n += 1
            if n % 10 == 0: print(f"  {n}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)

def label_one(j):
    key, png, q, items = j
    return {"key": key, "p": {str(t): [ask(png, q, it, t) for it in items] for t in TS}}

def paper_one(backend):
    def f(j):
        key, png, q, items = j; msgs = [{"role": "user", "content": [img(png), {"type": "text", "text": PAPER_JUDGE_PROMPT.format(user_prompt=q, rubric_items_formatted=paper_rubric_text(items))}]}]
        if backend == "q3vl": body = {"messages": msgs, "temperature": 0, "max_tokens": 1200}; url = "http://127.0.0.1:8099/v1/chat/completions"; hd = {}
        else:
            url = "https://openrouter.ai/api/v1/chat/completions"; hd = {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]}
            body = {"model": "deepseek/deepseek-v4.1-flash-1017", "messages": msgs, "max_tokens": 1200, "temperature": 0, "reasoning": {"effort": "none", "exclude": True}, "response_format": {"type": "json_object"}}
        s = None; txt = ""
        for a in range(3):
            try:
                txt = requests.post(url, json=body, headers=hd, timeout=900).json()["choices"][0]["message"]["content"]; o = parse_json(txt); o = o["items"] if isinstance(o, dict) else o
                s = [float(x["satisfaction"]) for x in o]
                if len(s) == 6: break
                s = None
            except Exception: time.sleep(2 * (a + 1))
        return {"key": key, "s": s, "raw": txt}
    return f

def label_plain(j):
    key, png, q, items = j
    return {"key": key, "p": [ask(png, q, it) for it in items]}

def pair_jobs():
    pairs = [json.loads(l) for l in open(ROOT / "data/ruler/pairs/pairs.jsonl")]; gt = gt_map(); png = {}; out = []
    for p in pairs:
        if p["pid"] not in png: png[p["pid"]] = render_png(gt[p["pid"]], 1000)
    for pid in dict.fromkeys(p["pid"] for p in pairs):
        r = next(x for x in (json.loads(l) for l in open(ROOT / "data/ruler/paper_eval.jsonl")) if x["id"] == pid); out.append((f"{pid}|pos", png[pid], r["instruction"], r["items"]))
    for i, p in enumerate(pairs): out.append((f"{p['pid']}|neg{i}", png[p["pid"]], p["neg_instruction"], p["items"]))
    return out

if __name__ == "__main__":
    st = sys.argv[1]; OUT.mkdir(parents=True, exist_ok=True)
    if st == "label": w = 4; run(jobs(sys.argv[2]), label_one, OUT / f"{sys.argv[2]}_q3vl_binary.jsonl", w)
    elif st == "plain": run(pair_jobs(), label_plain, OUT / "pairs_q3vl_plain.jsonl", 4)
    elif st == "paper": b = sys.argv[2]; run(jobs("rollouts"), paper_one(b), OUT / f"rollouts_{b}_paper.jsonl", 4 if b == "q3vl" else 8)
