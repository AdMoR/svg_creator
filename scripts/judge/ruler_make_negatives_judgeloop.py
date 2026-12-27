"""Judge-in-the-loop edits for one rubric item (default item 3, strong). Like ruler_make_negatives_multiround.py, but acceptance and feedback come from the 8B teacher
(Qwen3-VL-8B on :8099, per-item plain yes/no p(yes) at 1000 px) instead of a DeepSeek self-critique:
  accept : relaxed (default): target item p(yes) < 0.5 (other items may drop with it; the profile of what else dropped is recorded);
           --strict: additionally items 1 and 2 stay >= 0.5 and no other item that passed on the original drops below 0.5
  feedback to DeepSeek : the six p(yes) values, which condition failed, and the 8B's one-sentence reason for the target item
Note: negatives selected this way are ones the 8B flags by construction (so they cannot test the 8B's sensitivity).
usage: ruler_make_negatives_judgeloop.py <run|report> [--item 3] [--rounds 4] [--n-icon 10] [--n-illu 10]"""
import sys, json, argparse, io, concurrent.futures as cf
from pathlib import Path
import numpy as np, requests
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]
import ruler_make_negatives_llm as base, ruler_make_negatives_multiround as mr
from svg_drawer.common.seeds.render import render_png
import importlib.util
spec = importlib.util.spec_from_file_location("pi", ROOT / "scripts/judge/ruler_peritem.py"); pi = importlib.util.module_from_spec(spec); _a = sys.argv; sys.argv = ["x", "none"]; spec.loader.exec_module(pi); sys.argv = _a
OUT = ROOT / "data/ruler/llm_negatives_8b"; STRICT = False
REASON = 'The image was drawn for this instruction: "{q}"\nCriterion: {title}\nDescription: {description}\n\nIn one short sentence (max 30 words), say what in the image makes it satisfy or fail this criterion.'

def reason(png, r, it):
    body = {"messages": [{"role": "user", "content": [pi.img(png), {"type": "text", "text": REASON.format(q=r["instruction"], title=it["title"], description=it["description"])}]}], "temperature": 0, "max_tokens": 80}
    try: return requests.post("http://127.0.0.1:8099/v1/chat/completions", json=body, timeout=300).json()["choices"][0]["message"]["content"].strip()
    except Exception: return ""

def judge(png, r): return [pi.ask(png, r["instruction"], it) for it in r["items"]]

def profile(s, o, k):
    """what else dropped: pure = nothing else failed; co-fail = some other item failed; destroyed = items 1 and 2 both failed (subject gone)"""
    other = [i for i in range(6) if i != k and o[i] >= .5 and s[i] < .5]
    return "destroyed" if s[0] < .5 and s[1] < .5 else ("co-fail" if other else "pure")

def trajectory(r, g, k, rounds):
    it = r["items"][k]; orig = g[r["id"]]; pO = render_png(orig, 1000); po = render_png(orig, 512); so = judge(pO, r); hist = []; prev = None; fb = ""
    from PIL import Image
    for rd in range(1, rounds + 1):
        if rd == 1:
            o = mr.call(base.PROMPT.format(q=r["instruction"], band=base.BANDS["strong"], k=k + 1, title=it["title"], description=it["description"], guide=it["guide"],
                                            others="\n".join(f"- {x['title']}: {x['description']}" for i, x in enumerate(r["items"]) if i != k), hint=base.HINT[k], strength="strong", svg=orig))
        else:
            o = mr.call(mr.REVISE.format(q=r["instruction"], k=k + 1, title=it["title"], description=it["description"], guide=it["guide"], hint=base.HINT[k], orig=orig, r=rd - 1, prev=prev, problem=fb[0], advice=fb[1]))
        svg = (o or {}).get("svg"); step = {"round": rd, "change": (o or {}).get("change"), "svg": svg}
        if not svg: step["verdict"] = "no svg returned"; hist.append(step); fb = ("no valid SVG came back", "return valid JSON with the full SVG"); continue
        pe5 = render_png(svg, 512); prev = svg
        if not pe5: step["verdict"] = "render failed"; hist.append(step); fb = ("the SVG did not render (invalid markup)", "fix the markup"); continue
        diff = float(np.abs(np.asarray(Image.open(io.BytesIO(po)).convert("L"), float) - np.asarray(Image.open(io.BytesIO(pe5)).convert("L"), float)).mean() / 255); step["diff"] = diff
        if diff < 0.003: step["verdict"] = "no visible change"; hist.append(step); fb = ("the render is identical to the original (no visible change)", "make a much larger, clearly visible change to the shapes' geometry"); continue
        pe = render_png(svg, 1000); s = judge(pe, r); step["scores"] = s; (OUT / "png" / f"{r['id']}_r{rd}.png").write_bytes(pe)
        lost_other = [i for i in range(6) if i != k and so[i] >= .5 and s[i] < .5]; subj = min(s[0], s[1]) >= .5
        ok = s[k] < .5 and ((subj and not lost_other) if STRICT else True); step["profile"] = profile(s, so, k)
        step["verdict"] = "accepted" if ok else "revise"; hist.append(step)
        if ok: break
        why = []
        if s[k] >= .5: why.append(f"the judge still says the target item is satisfied (p(yes)={s[k]:.2f}; it must drop below 0.5)")
        if STRICT and not subj: why.append(f"the judge no longer recognises the subject (items 1/2 p(yes)={s[0]:.2f}/{s[1]:.2f}); the edit is too destructive")
        if STRICT and lost_other: why.append("other items that passed now fail: " + ", ".join(f"item {i + 1} ({r['items'][i]['title']}, p={s[i]:.2f})" for i in lost_other))
        step["reason"] = reason(pe, r, it) if s[k] >= .5 else ""
        fb = ("; ".join(why), f"Judge's comment on the target item: {step['reason']}" if step["reason"] else "keep the subject clearly recognisable while degrading only the silhouette")
    return {"pid": r["id"], "item": k, "orig_scores": so, "hist": hist}

def run(a):
    P, g = base.pick(a); k = a.item - 1; f = OUT / f"trajectories_i{a.item}.jsonl"; done = {json.loads(l)["pid"] for l in f.open()} if f.exists() else set(); todo = [r for r in P if r["id"] not in done]
    print("prompts todo", len(todo), flush=True)
    with cf.ThreadPoolExecutor(4) as ex, f.open("a") as fh:
        for t in ex.map(lambda r: trajectory(r, g, k, a.rounds), todo): fh.write(json.dumps(t) + "\n"); fh.flush()
    print("tokens in/out", mr.TOK, "approx DeepSeek cost $%.3f" % (mr.TOK[0] * 0.15e-6 + mr.TOK[1] * 0.6e-6))

def report(a):
    T = [json.loads(l) for l in open(OUT / f"trajectories_i{a.item}.jsonl")]; k = a.item - 1
    acc = [t for t in T if any(s.get("verdict") == "accepted" for s in t["hist"])]; rounds = [next(s["round"] for s in t["hist"] if s.get("verdict") == "accepted") for t in acc]
    print(f"prompts {len(T)}; accepted by the 8B {len(acc)} ({len(acc) / len(T):.0%}); at round: " + str({r: rounds.count(r) for r in sorted(set(rounds))}))
    fin = [next(s for s in t["hist"] if s.get("verdict") == "accepted")["scores"] for t in acc]
    prof = [next(s for s in t["hist"] if s.get("verdict") == "accepted").get("profile") for t in acc]; print("profile of accepted edits:", {p: prof.count(p) for p in sorted(set(prof))})
    if fin: print("accepted edits: item p(yes) mean %.2f (orig %.2f); subject items %.2f/%.2f" % (np.mean([f[k] for f in fin]), np.mean([t["orig_scores"][k] for t in acc]), np.mean([f[0] for f in fin]), np.mean([f[1] for f in fin])))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--item", type=int, default=3); ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--n-icon", type=int, default=10); ap.add_argument("--n-illu", type=int, default=10); ap.add_argument("--max-chars", type=int, default=6000); ap.add_argument("--strict", action="store_true"); a = ap.parse_args(); STRICT = a.strict; OUT = ROOT / ("data/ruler/llm_negatives_8b" if a.strict else "data/ruler/llm_negatives_8b_relaxed"); OUT.mkdir(parents=True, exist_ok=True); (OUT / "png").mkdir(exist_ok=True)
    {"run": run, "report": report}[a.stage](a)
