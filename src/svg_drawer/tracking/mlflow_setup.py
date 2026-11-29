"""svgd mlflow init: experiments, prompt registry, label schemas. Touches only `svg_drawer/` experiments."""
from __future__ import annotations

from pathlib import Path

import mlflow
from mlflow.genai.label_schemas import InputPassFail, InputText, create_label_schema

EXPERIMENTS = ["p0_setup", "p1_seeds", "p2_annotation", "p1b_base_samples", "p3_judge_data", "p4_judge", "p5_grpo", "p6_eval", "reviews"]
PROMPTS = ["svg.annotate", "svg.verify", "svg.add_detail", "svg.flip_detail", "svg.generalize", "svg.judge", "svg.policy"]
PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"

# name -> (input, instruction)
LABEL_SCHEMAS = {
    "description_faithful": (InputPassFail("pass", "fail"), "Does the description faithfully describe the image?"),
    "bad_items": (InputText(), "List rubric item ids, comma-separated (e.g. R3, R5) that are wrong or not visually checkable."),
    "tags_ok": (InputPassFail("pass", "fail"), "Are the tags correct?"),
    "keep_seed": (InputPassFail("yes", "no"), "Keep this seed?"),
    "label_correct": (InputPassFail("yes", "no"), "Is the pair label correct for the image?"),
    "ambiguous": (InputPassFail("yes", "no"), "Is the statement ambiguous for this image?"),
    "reward_agrees": (InputPassFail("yes", "no"), "Does the judge-based reward agree with your own assessment?"),
    "hacking": (InputPassFail("yes", "no"), "Does the output exploit the judge (hacking pattern)?"),
    "comment": (InputText(), "Free comment."),
}


def init_mlflow(cfg: dict) -> dict:
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    prefix = cfg["mlflow"]["experiment_prefix"]
    out = {"experiments": {}, "prompts": {}, "schemas": []}
    for e in EXPERIMENTS:
        exp = mlflow.set_experiment(f"{prefix}/{e}")
        out["experiments"][e] = exp.experiment_id
    for name in PROMPTS:
        text = (PROMPT_DIR / f"{name}.md").read_text().strip()
        existing = None
        try:
            existing = mlflow.genai.load_prompt(f"prompts:/{name}@latest")
        except Exception:
            pass
        if existing is not None and existing.template == text:
            out["prompts"][name] = existing.version
            continue
        pv = mlflow.genai.register_prompt(name=name, template=text, commit_message="init from src/svg_drawer/prompts")
        out["prompts"][name] = pv.version
    # Label schemas are experiment-scoped: create them in the `reviews` experiment.
    rev_id = out["experiments"]["reviews"]
    for name, (inp, instr) in LABEL_SCHEMAS.items():
        try:
            create_label_schema(name=name, type="feedback", input=inp, instruction=instr, enable_comment=False, experiment_id=rev_id)
        except mlflow.exceptions.MlflowException as e:  # already exists (overwrite is Databricks-only)
            if "exist" not in str(e).lower():
                raise
        out["schemas"].append(name)
    return out
