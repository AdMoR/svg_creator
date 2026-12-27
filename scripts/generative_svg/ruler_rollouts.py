"""Sample policy rollouts for the judge-distillation experiments: K samples per prompt from the base policy (vLLM, temperature 1),
rendered at --size px. Prompts = the first --n-icon/--n-illu rows of each source in data/ruler/paper_eval.jsonl.
Writes data/ruler/rollouts/{meta.jsonl,png/<gid>_<k>.png}. usage: ruler_rollouts.py [--k 8] [--n-icon 15] [--n-illu 15] [--size 1000]"""
import argparse, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--k", type=int, default=8); ap.add_argument("--n-icon", type=int, default=15); ap.add_argument("--n-illu", type=int, default=15)
    ap.add_argument("--size", type=int, default=1000); ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B"); ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--out", default=str(ROOT / "data/ruler/rollouts")); a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from svg_drawer.generative_svg.rl.rewards import extract_svg
    from svg_drawer.common.seeds.render import Renderer
    from svg_drawer.generative_svg.teacher.client import load_prompt
    out = Path(a.out); (out / "png").mkdir(parents=True, exist_ok=True)
    J = [json.loads(l) for l in open(ROOT / "data/ruler/paper_eval.jsonl")]
    P = [r for r in J if r["source"] == "icon"][: a.n_icon] + [r for r in J if r["source"] != "icon"][: a.n_illu]
    sysp = load_prompt("svg.policy")
    msgs = [[{"role": "system", "content": sysp}, {"role": "user", "content": r["user_prompt"]}] for r in P for _ in range(a.k)]
    llm = LLM(a.model, gpu_memory_utilization=0.5, max_model_len=a.max_tokens + 1024, dtype="bfloat16", seed=0, max_num_seqs=64)
    res = llm.chat(msgs, SamplingParams(temperature=1.0, max_tokens=a.max_tokens), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    texts = [r.outputs[0].text for r in res]; fin = [r.outputs[0].finish_reason == "stop" for r in res]; del llm
    rend = Renderer(8, a.size, "#ffffff", 2.0); svgs = [extract_svg(t) for t in texts]; idx = [i for i, s in enumerate(svgs) if s]
    pngs = dict(zip(idx, rend.render_many([svgs[i] for i in idx]))); rend.close(); n_ok = 0
    with (out / "meta.jsonl").open("w") as f:
        for i, t in enumerate(texts):
            r = P[i // a.k]; gid = f"{r['id']}_{i % a.k}"; ok = pngs.get(i) is not None
            if ok: (out / "png" / f"{gid}.png").write_bytes(pngs[i]); n_ok += 1
            f.write(json.dumps({"gid": gid, "pid": r["id"], "k": i % a.k, "source": r["source"], "finished": fin[i], "has_svg": svgs[i] is not None, "rendered": ok, "svg": svgs[i], "chars": len(t)}) + "\n")
    print(f"{len(texts)} rollouts, {sum(fin)} finished, {len(idx)} with svg, {n_ok} rendered")
