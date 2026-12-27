"""Hard negatives for the readability ladder: for each series, draw its instruction with small policies, keep the drawing the current judge
(v3_10k) scores highest (> --min-p08) among those Qwen3.8-27B scores low (P(yes) < --max-p27).

  ruler_hardneg.py gen    --policy P --tag T --n 4 [--limit N]   -> data/ruler/hardneg/cand/<T>/*.png + rows.jsonl
  ruler_hardneg.py score  --tags a,b                              -> adds p08
  ruler_hardneg.py pick   --tags a,b                              -> 27B (:8098) checks candidates from highest p08 down; data/ruler/hardneg/hardneg.jsonl
--limit N takes the first N of a fixed shuffle of the series (train + test)."""
import argparse, json, random, sys, time
import concurrent.futures as cf
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(ROOT / "scripts/judge"), str(ROOT / "scripts/generative_svg"), str(ROOT / "scripts/dataset/0_sources"), str(ROOT / "scripts/dataset/2_pair_generation"), str(ROOT / "scripts/dataset/2_pair_generation/ladder")]; sys.path.insert(0, str(ROOT / "src"))
D = ROOT / "data/ruler/hardneg"


def series(limit):
    from ruler_train_listwise3 import load
    tr, te = load(3); S = tr + te; random.Random(5).shuffle(S)
    return S[:limit] if limit else S


def rows_of(tag): return [json.loads(l) for l in (D / "cand" / tag / "rows.jsonl").open()]
def save(tag, rows): (D / "cand" / tag / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def gen(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from svg_drawer.generative_svg.rl.rewards import extract_svg
    from svg_drawer.common.seeds.render import Renderer
    from ruler_rl08 import messages
    out = D / "cand" / a.tag; out.mkdir(parents=True, exist_ok=True)
    S = series(a.limit); tok = AutoTokenizer.from_pretrained(a.policy)
    if a.skip_tags:   # series already handled by earlier tags (candidates generated before)
        seen = {r["pid"] for t in a.skip_tags.split(",") for r in rows_of(t)}; S = [s for s in S if s["pid"] not in seen]; print("gen: series to do", len(S), flush=True)
    llm = LLM(model=a.policy, max_model_len=a.cap + 1024, gpu_memory_utilization=0.6, limit_mm_per_prompt={"image": 0, "video": 0}, seed=a.seed)
    ren = Renderer(8, 1000, "#ffffff"); rows = []; t0 = time.time()
    for c0 in range(0, len(S), 500):
        C = S[c0:c0 + 500]
        ids = [tok.apply_chat_template(messages(s["r"]), add_generation_prompt=True, tokenize=False, enable_thinking=False) for s in C]
        res = llm.generate(ids, SamplingParams(n=a.n, temperature=1.0, max_tokens=a.cap))
        flat = [(s, k, extract_svg(c.text)) for s, o in zip(C, res) for k, c in enumerate(o.outputs)]
        ok = [i for i, f in enumerate(flat) if f[2]]; pngs = ren.render_many([flat[i][2] for i in ok])
        for i, png in zip(ok, pngs):
            if png is None: continue
            s, k, svg = flat[i]; name = f"{s['pid']}_{k}"
            (out / f"{name}.png").write_bytes(png); (out / f"{name}.svg").write_text(svg); rows.append({"name": name, "pid": s["pid"], "split": s["split"]})
        save(a.tag, rows); print(f"gen {a.tag} series {c0 + len(C)}/{len(S)} drawings {len(rows)} {time.time() - t0:.0f}s", flush=True)
    ren.close()


def score(a):
    from ruler_rl08 import Judge08
    J = Judge08(); R = {s["pid"]: s["r"] for s in series(0)}
    for tag in a.tags.split(","):
        rows = rows_of(tag); t0 = time.time()
        for r in rows: r["p08"] = J((D / "cand" / tag / f"{r['name']}.png").read_bytes(), R[r["pid"]]["instruction"], R[r["pid"]]["items"])
        save(tag, rows); hi = sum(r["p08"] > a.min_p08 for r in rows)
        print(f"score {tag}: {len(rows)} drawings, {hi} above {a.min_p08}, {time.time() - t0:.0f}s", flush=True)


def pick(a):
    from ruler_eval_pairjudge import ask_27b
    R = {s["pid"]: s["r"] for s in series(0)}; by = {}
    for tag in a.tags.split(","):
        for r in rows_of(tag): by.setdefault(r["pid"], []).append({**r, "tag": tag})
    done = {json.loads(l)["pid"] for l in (D / "hardneg.jsonl").open()} if (D / "hardneg.jsonl").exists() else set()

    def one(pid):
        calls = 0
        for c in sorted(by[pid], key=lambda c: -c["p08"]):
            if c["p08"] <= a.min_p08 or calls >= 4: break
            path = D / "cand" / c["tag"] / f"{c['name']}.png"
            p = ask_27b(path.read_bytes(), R[pid]["instruction"], R[pid]["items"][0]); calls += 1
            if p is not None and p < a.max_p27:
                return {"pid": pid, "split": c["split"], "path": str(path.relative_to(D)), "tag": c["tag"], "p08": round(c["p08"], 4), "p27": round(p, 4), "calls": calls}
        return {"pid": pid, "path": None, "calls": calls}
    todo = [p for p in by if p not in done]; t0 = time.time(); out = []
    with cf.ThreadPoolExecutor(2) as ex, (D / "hardneg.jsonl").open("a") as f:
        for i, r in enumerate(ex.map(one, todo)):
            out.append(r); f.write(json.dumps(r) + "\n"); f.flush()
            if (i + 1) % 200 == 0: print(f"pick {i + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    got = [r for r in out if r["path"]]
    print(f"pick: {len(got)}/{len(out)} series got a hard negative, {sum(r['calls'] for r in out)} 27B calls, {time.time() - t0:.0f}s, from " +
          str({t: sum(r["tag"] == t for r in got) for t in a.tags.split(",")}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["gen", "score", "pick"])
    ap.add_argument("--policy", default=str(ROOT / "data/checkpoints/coarse_v1/merged")); ap.add_argument("--tag", default="coarse"); ap.add_argument("--tags", default="coarse,base")
    ap.add_argument("--n", type=int, default=4); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--cap", type=int, default=4096); ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--skip-tags", default=""); ap.add_argument("--min-p08", type=float, default=0.5); ap.add_argument("--max-p27", type=float, default=0.2)
    a = ap.parse_args(); globals()[a.cmd](a)
