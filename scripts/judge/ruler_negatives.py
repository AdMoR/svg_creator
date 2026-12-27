"""Build the mismatched (negative) rubric pairs for the first judge-distillation test and check, per item, that the item really is a negative.
For each of the first --n-icon/--n-illu prompts of data/ruler/paper_eval.jsonl (image = its reference render) pick --n-random random and --n-hard hard rubrics from
the paper's training rubrics (same source; hard = most similar instruction text by TF-IDF). A text-only LLM (Qwen3.8-27B on :8098) then answers, for every item of
the other rubric: "does this criterion require something a faithful drawing of the image's instruction would NOT show?" -> p_neg. Items with p_neg >= --keep are valid
negatives; the others (generic items such as 'clean rendering') are masked out of the negative targets.
usage: ruler_negatives.py [--n-icon 50] [--n-illu 50] [--n-random 1] [--n-hard 2] [--keep 0.7]"""
import argparse, json, math, os, random, time, concurrent.futures as cf
from pathlib import Path
import numpy as np, requests
from sklearn.feature_extraction.text import TfidfVectorizer
ROOT = Path(__file__).resolve().parents[2]
Q = """A drawing was made for this instruction: "{a}"
A different rubric (written for another drawing task) contains this criterion:
Title: {title}
Description: {description}
Scoring guide: {guide}

Question: does this criterion require something that a faithful, well-made drawing of the instruction above would NOT show (a different subject, component, colour, composition or style)?
Answer yes if the criterion asks for something absent from or contradicted by that drawing; answer no if a good drawing of the instruction could satisfy it (for example a generic quality or style criterion).
Answer with exactly one word: yes or no."""

def p_yes(r):
    y = n = 0.0
    for t in r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]:
        w = t["token"].strip().lower(); e = math.exp(t["logprob"]); y += e * (w == "yes"); n += e * (w == "no")
    return y / (y + n) if y + n else None

def ask(a, it):
    body = {"messages": [{"role": "user", "content": Q.format(a=a, title=it["title"], description=it["description"], guide=it["guide"])}], "temperature": 0, "max_tokens": 1,
            "logprobs": True, "top_logprobs": 20, "chat_template_kwargs": {"enable_thinking": False}}
    for k in range(3):
        try: return p_yes(requests.post("http://127.0.0.1:8098/v1/chat/completions", json=body, timeout=300).json())
        except Exception: time.sleep(2 * (k + 1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n-icon", type=int, default=50); ap.add_argument("--n-illu", type=int, default=50); ap.add_argument("--n-random", type=int, default=1)
    ap.add_argument("--n-hard", type=int, default=2); ap.add_argument("--keep", type=float, default=0.7); ap.add_argument("--out", default=str(ROOT / "data/ruler/pairs/pairs.jsonl")); a = ap.parse_args()
    E = [json.loads(l) for l in open(ROOT / "data/ruler/paper_eval.jsonl")]; T = [json.loads(l) for l in open(ROOT / "data/ruler/paper_train.jsonl")]
    P = [r for r in E if r["source"] == "icon"][: a.n_icon] + [r for r in E if r["source"] != "icon"][: a.n_illu]; rng = random.Random(0); pairs = []
    SET = os.environ.get("RULER_SET", "")
    if SET: P = [json.loads(l) for l in open(ROOT / f"data/ruler/{SET}/drawings.jsonl")]; a.out = str(ROOT / f"data/ruler/{SET}/pairs.jsonl")
    for src in ("icon", "illustration"):
        pool = [r for r in T if r["source"] == src]; vec = TfidfVectorizer(stop_words="english").fit([r["instruction"] for r in pool]); X = vec.transform([r["instruction"] for r in pool])
        for r in [p for p in P if p["source"] == src]:
            s = (X @ vec.transform([r["instruction"]]).T).toarray().ravel(); order = np.argsort(-s); hard = [int(i) for i in order if s[i] < 0.95][: a.n_hard]
            rand = rng.sample([i for i in range(len(pool)) if i not in hard], a.n_random)
            for kind, ids in (("hard", hard), ("random", rand)):
                for i in ids: pairs.append({"pid": r["id"], "source": src, "instruction": r["instruction"], "neg_id": pool[i]["id"], "neg_instruction": pool[i]["instruction"], "kind": kind, "sim": float(s[i]), "items": pool[i]["items"]})
    done = [json.loads(l) for l in open(a.out)] if SET and Path(a.out).exists() else []; have = {(p["pid"], p["neg_id"]) for p in done}
    todo = [p for p in pairs if (p["pid"], p["neg_id"]) not in have]; print(len(todo), "pairs to check", flush=True); t0 = time.time()
    with cf.ThreadPoolExecutor(2) as ex, open(a.out, "a" if SET else "w") as f:
        for n, p in enumerate(todo):
            p["p_neg"] = list(ex.map(lambda it: ask(p["instruction"], it), p["items"])); p["valid"] = [bool(v is not None and v >= a.keep) for v in p["p_neg"]]
            f.write(json.dumps(p) + "\n"); f.flush()
            if n % 100 == 0: print(f"  {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    pairs = done + todo
    v = np.array([p["valid"] for p in pairs]); print("valid negative items: %.0f%%" % (100 * v.mean()))
    print("by item (1-6):", np.round(v.mean(0), 2)); print("by kind:", {k: round(float(np.mean([p["valid"] for p in pairs if p["kind"] == k])), 2) for k in ("hard", "random")})
    print("pairs with all 6 valid: %.0f%%, with >=3 valid: %.0f%%" % (100 * v.all(1).mean(), 100 * (v.sum(1) >= 3).mean()))
