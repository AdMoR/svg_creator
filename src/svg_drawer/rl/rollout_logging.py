"""Sampled rollout tracing (every Nth group). Autolog stays OFF inside the GRPO loop."""
from __future__ import annotations

import mlflow
from mlflow.entities import AssessmentSource, AssessmentSourceType


def log_rollout(step: int, seed_id: str, run_id: str, prompt: str, completion: str, png: bytes | None, rubric: list[str], info: dict, reward: float):
    with mlflow.start_span(name="rollout") as span:
        span.set_inputs({"prompt": prompt, "rubric": rubric})
        span.set_outputs({"completion": completion[:6000], "reward": reward})
        tid = span.trace_id
        mlflow.update_current_trace(tags={"step": str(step), "seed_id": seed_id, "run_id": run_id})
    mlflow.flush_trace_async_logging()  # feedback needs the trace to exist server-side
    if png is not None:
        mlflow.log_image(png_to_pil(png), f"rollouts/step{step:05d}_{seed_id}.png")
    src = AssessmentSource(source_type=AssessmentSourceType.LLM_JUDGE, source_id="svg_judge")
    for k, (item, p) in enumerate(zip(info.get("items", []), info.get("p_yes", [])), start=1):
        mlflow.log_feedback(trace_id=tid, name=f"judge/R{k}", value=bool(item), rationale=f"p(yes)={p:.3f}", source=src)
    mlflow.log_feedback(trace_id=tid, name="judge/R0", value=bool(info.get("r0")), source=AssessmentSource(source_type=AssessmentSourceType.CODE, source_id="render"))
    return tid


def png_to_pil(png: bytes):
    import io

    from PIL import Image

    return Image.open(io.BytesIO(png))
