"""Side-effect checks for the pairwise-trained 0.8B judge on the validation prompts, zero-shot vs trained adapter:
 (a) absolute separation on the trained pairs (P(yes) pos > 0.5, neg < 0.5), (b) specificity: drop of P(yes) on the degraded item vs on the five other items,
 (c) mismatched rubrics (not seen in training): own-rubric items vs genuine-negative items of another prompt's rubric (data/ruler/pairs/pairs.jsonl), AUC.
usage: ruler_eval_pairjudge.py --adapter data/ruler/pairjudge/q27_v1/adapter [--builder qwen27]"""
import sys, json, argparse
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
import concurrent.futures as cf
from ruler_train_pairjudge import Judge, load_pairs, SET
import ruler_peritem as pi

def ask_27b(png, q, item):
    body = {"messages": [{"role": "user", "content": [pi.img(png), {"type": "text", "text": pi.Q_PLAIN.format(q=q, title=item["title"], description=item["description"], guide=item["guide"])}]}],
            "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 20, "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
    r = pi.post("http://127.0.0.1:8098/v1/chat/completions", body); return pi.p_yes(r) if r else None
pi.ask_url = ask_27b

def auc(a, b): a, b = np.array(a), np.array(b); return float(((a[:, None] > b[None]).sum() + .5 * (a[:, None] == b[None]).sum()) / (len(a) * len(b)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--adapter", default=""); ap.add_argument("--q27", action="store_true"); ap.add_argument("--prompts", type=int, default=0); ap.add_argument("--builder", default="qwen27"); a = ap.parse_args()
    va = [p for p in load_pairs(a.builder) if p["val"]]; pids = list(dict.fromkeys(p["pid"] for p in va))[: a.prompts or None]; va = [p for p in va if p["pid"] in pids]; byp = {p["pid"]: p for p in va}
    mm = [x for x in map(json.loads, open(ROOT / (f"data/ruler/{SET}/pairs.jsonl" if SET else "data/ruler/pairs/pairs.jsonl"))) if x["pid"] in byp]
    out = {}; wrongs = [(x, k) for x in mm for k in range(6) if x["valid"][k]]
    keys = [(byp[pid]["pos"], byp[pid]["r"], k) for pid in pids for k in range(1, 7)] + [(p["neg"], p["r"], k) for p in va for k in range(1, 7)] + [(byp[x["pid"]]["pos"], {"instruction": x["neg_instruction"], "items": x["items"]}, k + 1) for x, k in wrongs]
    def metrics(tag, Z):
        sig = lambda x: float(1 / (1 + np.exp(-np.clip(x, -500, 500))))
        V = [sig(z) for z in Z]; it = iter(V); zi = iter(Z); zpos = {pid: [next(zi) for _ in range(6)] for pid in pids}; zneg = [[next(zi) for _ in range(6)] for p in va]; zwrong = list(zi); pos = {pid: [next(it) for _ in range(6)] for pid in pids}; neg = [(p, [next(it) for _ in range(6)]) for p in va]; wrong = list(it); own = [v for pid in pids for v in pos[pid]]
        tp = [pos[p["pid"]][p["item"] - 1] for p, v in neg]; tn = [v[p["item"] - 1] for p, v in neg]
        drop_t = [pos[p["pid"]][p["item"] - 1] - v[p["item"] - 1] for p, v in neg]; drop_o = [np.mean([pos[p["pid"]][k] - v[k] for k in range(6) if k != p["item"] - 1]) for p, v in neg]
        per = {k: (round(float(np.mean([d for d, (p, _) in zip(drop_t, neg) if p["item"] == k])), 2), round(float(np.mean([d for d, (p, _) in zip(drop_o, neg) if p["item"] == k])), 2)) for k in range(1, 7)}
        out[tag] = {"pairs": len(va), "pair_acc": round(float(np.mean([v[p["item"] - 1] < zpos[p["pid"]][p["item"] - 1] for p, v in zip(va, zneg)])), 3), "pair_ties": round(float(np.mean([v[p["item"] - 1] == zpos[p["pid"]][p["item"] - 1] for p, v in zip(va, zneg)])), 3), "positive_yes": round(float(np.mean(np.array(tp) > .5)), 3), "negative_no": round(float(np.mean(np.array(tn) < .5)), 3),
                    "drop_target": round(float(np.mean(drop_t)), 3), "drop_other_items": round(float(np.mean(drop_o)), 3), "drop_target_vs_other_by_item": per,
                    "mismatch_AUC": round(auc([z for pid in pids for z in zpos[pid]], zwrong), 3), "mismatch_P_own": round(float(np.mean(own)), 3), "mismatch_P_wrong": round(float(np.mean(wrong)), 3), "n_wrong_items": len(wrong)}
        print(tag, json.dumps(out[tag]), flush=True)
    if a.q27:
        def one(key):
            path, r, k = key; it = r["items"][k - 1]; v = pi.ask_url(Path(path).read_bytes(), r["instruction"], it); return v
        with cf.ThreadPoolExecutor(2) as ex: V = list(ex.map(one, keys))
        print("failed calls", sum(v is None for v in V), flush=True); metrics("qwen27", [float(np.log(np.clip(0.5 if v is None else v, 1e-12, 1) / np.clip(1 - (0.5 if v is None else v), 1e-12, 1))) for v in V])
        (ROOT / f"data/ruler/pairjudge/q27_judge{a.prompts or str()}{SET}.json").write_text(json.dumps(out, indent=1))
    else:
        J = Judge("Qwen/Qwen3.5-0.8B", 0, 1000, "cuda")
        def run(tag):
            J.model.eval()
            with torch.no_grad(): metrics(tag, [float(J.z(*key)) for key in keys])
        run("zero-shot")
        from peft import PeftModel
        J.model = PeftModel.from_pretrained(J.model, a.adapter).to("cuda"); run("trained")
        (Path(a.adapter).parent / (f"side_effects{a.prompts or str()}.json")).write_text(json.dumps(out, indent=1))
