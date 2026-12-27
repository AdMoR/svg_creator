"""P1b: base-policy samples with vLLM (teacher OFF). 2 samples/train seed at T=1.0; keep R0 failures."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from svg_drawer.generative_svg.rl.rewards import extract_svg
from svg_drawer.common.seeds.render import Renderer
from svg_drawer.generative_svg.teacher.client import load_prompt


def sample_base(cfg: dict, p2_run: str, run_id: str, n_samples: int = 2, adapter: str | None = None) -> Path:
    import mlflow
    from vllm import LLM, SamplingParams

    ann = pd.read_parquet(Path(cfg["data_dir"]) / "p2" / p2_run / "annotations.parquet")
    ann = ann[ann.split == "train"]
    out = Path(cfg["data_dir"]) / "p1b" / run_id
    (out / "renders").mkdir(parents=True, exist_ok=True)
    llm = LLM(cfg["policy"]["model"], gpu_memory_utilization=0.5, max_model_len=4096, enable_lora=bool(adapter), max_lora_rank=32)
    sp = SamplingParams(n=n_samples, temperature=1.0, max_tokens=cfg["policy"]["max_completion"])
    sys_p = load_prompt("svg.policy")
    msgs = [[{"role": "system", "content": sys_p}, {"role": "user", "content": d}] for d in ann.description]
    from vllm.lora.request import LoRARequest
    outs = llm.chat(msgs, sp, lora_request=LoRARequest('policy', 1, adapter) if adapter else None, chat_template_kwargs={"enable_thinking": False})
    renderer = Renderer(8, cfg["render"]["size"], cfg["render"]["background"], cfg["render"]["timeout_s"])
    rows = []
    for r, o in zip(ann.itertuples(), outs):
        for k, c in enumerate(o.outputs):
            svg = extract_svg(c.text)
            png = renderer.render(svg) if svg else None
            path = None
            if png:
                path = out / "renders" / f"{r.seed_id}_{k}.png"; path.write_bytes(png)
            rows.append({"seed_id": r.seed_id, "sample": k, "completion": c.text, "svg": svg, "render_path": str(path) if path else None,
                         "r0": png is not None, "n_tokens": len(c.token_ids)})
    renderer.close()
    df = pd.DataFrame(rows)
    df.to_parquet(out / "samples.parquet", index=False)
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(f"{cfg['mlflow']['experiment_prefix']}/p1b_base_samples")
    with mlflow.start_run(run_name=run_id):
        mlflow.log_metrics({"base_r0_rate": float(df.r0.mean()), "mean_tokens": float(df.n_tokens.mean())})
    return out
