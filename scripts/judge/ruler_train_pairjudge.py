"""Train a Qwen3.5-0.8B per-criterion judge (LoRA) to separate a positive from its relative negative on the degraded criterion.
Input per sample: image + the drawing instruction + one rubric criterion + 'does the image satisfy this criterion? yes/no'. Score z = logit(yes) - logit(no) at the answer
position, P(yes) = sigmoid(z). Data: pairs (positive render, negative render, criterion k) from data/ruler/harness_<builder>/ (positive = RULER reference, negative = harness edit
of criterion k only). Loss: pairwise ranking  softplus(-(z_pos - z_neg)/tau)  [+ optional anchor: BCE(P(yes_pos), 1) * --anchor]. Split by prompt (every 5th prompt = validation).
Metric: share of validation pairs with P(yes)(negative) < P(yes)(positive), overall and per criterion, before training (zero-shot) and after each epoch.
usage: ruler_train_pairjudge.py --builder deepseek [--epochs 2] [--lr 1e-4] [--rank 32] [--tau 1] [--anchor 0] [--size 1000] [--max-train-pairs 0] [--out data/ruler/pairjudge/run]"""
import sys, json, time, random, argparse
from pathlib import Path
import numpy as np, torch
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
import ruler_peritem as pi

SET = __import__("os").environ.get("RULER_SET", "")

def load_pairs(builder):
    if SET:
        byid = {r["id"]: r for r in map(json.loads, open(ROOT / f"data/ruler/{SET}/drawings.jsonl"))}; d = ROOT / f"data/ruler/harness_{builder}_{SET}"; out = []
        for e in map(json.loads, open(d / "episodes.jsonl")):
            pos = ROOT / f"data/ruler/harness_pos/{e['pid']}.png"; neg = d / "png" / f"{e['pid']}_i{e['item']}.png"
            if e["accepted"] and pos.exists() and neg.exists(): out.append({"pid": e["pid"], "item": e["item"], "pos": pos, "neg": neg, "r": byid[e["pid"]], "val": byid[e["pid"]]["split"] == "test"})
        return out
    J = [json.loads(l) for l in open(ROOT / "data/ruler/paper_eval.jsonl")]; order = [r["id"] for r in J[:100][:50] + J[100:][:50]]; byid = {r["id"]: r for r in J}
    d = ROOT / f"data/ruler/harness_{builder}"; pairs = []
    for l in open(d / "episodes.jsonl"):
        e = json.loads(l); pos = ROOT / f"data/ruler/harness_pos/{e['pid']}.png"; neg = d / "png" / f"{e['pid']}_i{e['item']}.png"
        if e["accepted"] and pos.exists() and neg.exists(): pairs.append({"pid": e["pid"], "item": e["item"], "pos": pos, "neg": neg, "r": byid[e["pid"]], "val": order.index(e["pid"]) % 5 == 0})
    return pairs

def wrong_rubric_pairs(edit_pairs):
    """Same image, item k of its own rubric (positive) vs item k of another prompt's rubric (negative), only where the 27B check says the item is a real negative
    (data/ruler/pairs/pairs.jsonl). The judge sees the other rubric's own instruction. Split follows the image's prompt."""
    byp = {p["pid"]: p for p in edit_pairs}; out = []
    for x in map(json.loads, open(ROOT / (f"data/ruler/{SET}/pairs.jsonl" if SET else "data/ruler/pairs/pairs.jsonl"))):
        p = byp.get(x["pid"])
        if not p: continue
        r = {"instruction": x["neg_instruction"], "items": x["items"]}
        out += [{**p, "item": k + 1, "neg": p["pos"], "neg_r": r, "kind": "wrong"} for k in range(6) if x["valid"][k]]
    return out

class Judge:
    def __init__(self, name, rank, size, dev, dropout=0.0):
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.proc = AutoProcessor.from_pretrained(name); tok = self.proc.tokenizer; self.size, self.dev = size, dev
        self.model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16).to(dev)
        self.yes = torch.tensor([tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")], device=dev); self.no = torch.tensor([tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")], device=dev)
        self.peft = False
        if rank:
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)", lora_dropout=dropout)
            self.model = get_peft_model(self.model, cfg); self.model.print_trainable_parameters()
            for p in self.model.parameters():
                if p.requires_grad: p.data = p.data.float()
            self.model.enable_input_require_grads(); self.model.gradient_checkpointing_enable(); self.peft = True

    def inputs(self, path, r, item):
        it = r["items"][item - 1]; img = Image.open(path).convert("RGB").resize((self.size, self.size))
        txt = pi.Q_PLAIN.format(q=r["instruction"], title=it["title"], description=it["description"], guide=it["guide"])
        t = self.proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": txt}]}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
        return {k: v.to(self.dev) for k, v in self.proc(text=[t], images=[img], return_tensors="pt").items()}

    def z(self, path, r, item):
        lg = self.model(**self.inputs(path, r, item), logits_to_keep=1).logits[0, -1].float()
        return torch.logsumexp(lg[self.yes], 0) - torch.logsumexp(lg[self.no], 0)

def evaluate(J, pairs, tag, log):
    J.model.eval(); res = []
    with torch.no_grad():
        for p in pairs: res.append((p["item"], J.z(p["pos"], p["r"], p["item"]).item(), J.z(p["neg"], p.get("neg_r", p["r"]), p["item"]).item()))
    R = np.array(res); acc = float((R[:, 1] > R[:, 2]).mean()); sig = lambda x: 1 / (1 + np.exp(-x))
    per = {int(i): round(float((R[R[:, 0] == i][:, 1] > R[R[:, 0] == i][:, 2]).mean()), 3) for i in sorted(set(R[:, 0])) if (R[:, 0] == i).sum()}
    out = {"tag": tag, "n": len(R), "acc": round(acc, 3), "per_item": per, "mean_P_pos": round(float(sig(R[:, 1]).mean()), 3), "mean_P_neg": round(float(sig(R[:, 2]).mean()), 3), "mean_margin_z": round(float((R[:, 1] - R[:, 2]).mean()), 3)}
    print("EVAL", json.dumps(out), flush=True); log.append(out); J.model.train(); return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--builder", default="deepseek"); ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--tau", type=float, default=1.0); ap.add_argument("--anchor", type=float, default=0.0); ap.add_argument("--size", type=int, default=1000); ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-train-pairs", type=int, default=0); ap.add_argument("--max-val-pairs", type=int, default=0); ap.add_argument("--out", default=str(ROOT / "data/ruler/pairjudge/run")); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--wrong-rubric", action="store_true"); ap.add_argument("--within", type=float, default=0.0, help="weight: on the edited image the degraded criterion should score below another criterion"); ap.add_argument("--prompts", type=int, default=0, help="test run: N train and N validation drawings"); a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    P = load_pairs(a.builder)
    if a.prompts:
        keep = set(list(dict.fromkeys(p["pid"] for p in P if not p["val"]))[: a.prompts] + list(dict.fromkeys(p["pid"] for p in P if p["val"]))[: a.prompts]); P = [p for p in P if p["pid"] in keep]
    tr = [p for p in P if not p["val"]]; va = [p for p in P if p["val"]]
    if a.wrong_rubric:
        w = wrong_rubric_pairs(P); tr += [p for p in w if not p["val"]]; print("wrong-rubric train pairs", sum(not p["val"] for p in w), flush=True)
    random.shuffle(tr)
    if a.max_train_pairs: tr = tr[: a.max_train_pairs]
    if a.max_val_pairs: va = va[: a.max_val_pairs]
    print(f"pairs: train {len(tr)} val {len(va)} ({len({p['pid'] for p in tr})} / {len({p['pid'] for p in va})} prompts)", flush=True)
    J = Judge("Qwen/Qwen3.5-0.8B", a.rank, a.size, "cuda"); log = []; evaluate(J, va, "zero-shot", log)
    opt = torch.optim.AdamW([p for p in J.model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0); steps = 0; t0 = time.time(); run = []
    for ep in range(1, a.epochs + 1):
        random.shuffle(tr); J.model.train()
        for i, p in enumerate(tr):
            zp, zn = J.z(p["pos"], p["r"], p["item"]), J.z(p["neg"], p.get("neg_r", p["r"]), p["item"])
            loss = torch.nn.functional.softplus(-(zp - zn) / a.tau)
            if a.anchor: loss = loss + a.anchor * torch.nn.functional.softplus(-zp)
            if a.anchor and p.get("kind") == "wrong": loss = loss + a.anchor * torch.nn.functional.softplus(zn)   # verified wrong-rubric item: label "no"
            if a.within and not p.get("kind"):
                other = random.choice([k for k in range(1, 7) if k != p["item"]]); loss = loss + a.within * torch.nn.functional.softplus(-(J.z(p["neg"], p["r"], other) - zn) / a.tau)
            (loss / a.grad_accum).backward(); run.append((float(loss), float(zp > zn)))
            if (i + 1) % a.grad_accum == 0 or i + 1 == len(tr):
                torch.nn.utils.clip_grad_norm_([q for q in J.model.parameters() if q.requires_grad], 1.0); opt.step(); opt.zero_grad(); steps += 1
                if steps % 5 == 0: r = run[-40:]; print(f"epoch {ep} step {steps} pair {i + 1}/{len(tr)} loss {np.mean([x[0] for x in r]):.3f} train-acc {np.mean([x[1] for x in r]):.2f} {time.time() - t0:.0f}s", flush=True)
        evaluate(J, va, f"epoch {ep}", log); J.model.save_pretrained(out / "adapter")
    J.model.save_pretrained(out / "adapter"); json.dump({"args": vars(a), "eval": log, "train_seconds": round(time.time() - t0)}, open(out / "log.json", "w"), indent=1); print("saved", out)
