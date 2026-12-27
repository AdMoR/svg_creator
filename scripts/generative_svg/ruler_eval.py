"""Held-out evaluation with the RULER judge (same judge server as training). Generates k samples per eval prompt for each model,
renders, scores, and writes per-model jsonl + sample grids + a summary table.
usage: ruler_eval.py --models base=Qwen/Qwen3.5-0.8B trained=data/ruler/RUN/final_merged [--n 200] [--k 2] [--out data/ruler/eval]
(needs the judge server running; generation uses vLLM with a small memory share)"""
import argparse, json, os, io
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--rubrics", default=str(ROOT / "data/ruler/paper_eval.jsonl"))
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--k", type=int, default=2); ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--vllm-mem", type=float, default=0.15); ap.add_argument("--max-num-seqs", type=int, default=64); ap.add_argument("--out", default=str(ROOT / "data/ruler/eval"))
    ap.add_argument("--judge-url", default=os.environ.get("JUDGE_URL", "http://127.0.0.1:8098/v1/chat/completions"))
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import numpy as np
    from PIL import Image
    from vllm import LLM, SamplingParams
    from svg_drawer.generative_svg.rl.ruler_judge import RulerJudge
    from svg_drawer.generative_svg.rl.rewards import extract_svg
    from svg_drawer.common.seeds.render import Renderer
    from svg_drawer.generative_svg.teacher.client import load_prompt
    R = [json.loads(l) for l in open(a.rubrics)][:a.n]; sysp = load_prompt("svg.policy")
    judge = RulerJudge(a.judge_url); rend = Renderer(8, 512, "#ffffff", 2.0); summ = []
    msgs = [[{"role": "system", "content": sysp}, {"role": "user", "content": r.get("user_prompt") or r["instruction"]}] for r in R for _ in range(a.k)]
    meta = [(r["instruction"], r["items"], r["id"]) for r in R for _ in range(a.k)]
    for spec in a.models:
        name, path = spec.split("=", 1)
        llm = LLM(path, gpu_memory_utilization=a.vllm_mem, max_model_len=a.max_tokens + 1024, dtype="bfloat16", seed=0, max_num_seqs=a.max_num_seqs)
        res = llm.chat(msgs, SamplingParams(temperature=1.0, max_tokens=a.max_tokens), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        texts = [r.outputs[0].text for r in res]; fin = [r.outputs[0].finish_reason == "stop" for r in res]
        del llm
        import gc, torch; gc.collect(); torch.cuda.empty_cache()
        svgs = [extract_svg(t) for t in texts]; idx = [i for i, s in enumerate(svgs) if s]
        pngs = dict(zip(idx, rend.render_many([svgs[i] for i in idx]))); ok = [i for i in idx if pngs.get(i) is not None]
        det = judge.score_many([pngs[i] for i in ok], [meta[i][0] for i in ok], [meta[i][1] for i in ok], detail=True)
        Rw = [0.0] * len(texts)
        for i, (r, s, raw) in zip(ok, det): Rw[i] = r if r is not None else 0.0
        with (out / f"{name}.jsonl").open("w") as f:
            for i in range(len(texts)): f.write(json.dumps({"id": meta[i][2], "instruction": meta[i][0], "R": Rw[i], "valid": i in ok, "finished": fin[i], "svg": svgs[i]}) + "\n")
        (out / name).mkdir(exist_ok=True)
        for i in ok[:40]: (out / name / f"{i:04d}_R{Rw[i]:.2f}.png").write_bytes(pngs[i])
        v = [Rw[i] for i in ok]
        summ.append({"model": name, "n": len(texts), "valid_frac": len(ok) / len(texts), "finished_frac": float(np.mean(fin)), "mean_R_all": float(np.mean(Rw)), "mean_R_valid": float(np.mean(v)) if v else 0.0})
        print(summ[-1], flush=True)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print("\n| model | n | valid | finished | mean R (all) | mean R (valid) |\n|---|---|---|---|---|---|")
    for s in summ: print(f"| {s['model']} | {s['n']} | {s['valid_frac']:.2f} | {s['finished_frac']:.2f} | {s['mean_R_all']:.3f} | {s['mean_R_valid']:.3f} |")
