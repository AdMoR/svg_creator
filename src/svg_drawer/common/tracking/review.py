"""svgd review create/pull. The human labels in the MLflow UI; the agent never fills HUMAN labels."""
from __future__ import annotations

from pathlib import Path

import mlflow
import pandas as pd
from mlflow.genai.labeling import create_labeling_session

GATES = {
    "G2": {"schemas": ["description_faithful", "bad_items", "tags_ok", "keep_seed", "comment"], "experiment": "p2_annotation"},
    "G3": {"schemas": ["label_correct", "ambiguous", "comment"], "experiment": "p3_judge_data"},
    "G5": {"schemas": ["reward_agrees", "hacking", "comment"], "experiment": "p5_grpo"},
}


def create_review(cfg: dict, gate: str, batch: str, n: int, tag_key: str = "batch") -> str:
    g = GATES[gate]
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    exp = mlflow.set_experiment(f"{cfg['mlflow']['experiment_prefix']}/{g['experiment']}")
    traces = mlflow.search_traces(experiment_ids=[exp.experiment_id], max_results=max(n * 5, 200))
    if len(traces) == 0:
        raise RuntimeError("no traces found for this gate/experiment")
    traces = traces.sample(min(n, len(traces)), random_state=0)
    session = create_labeling_session(name=f"{gate}-{batch}", label_schemas=g["schemas"])
    session.add_traces(traces)
    return session.url


def pull_review(cfg: dict, gate: str, batch: str) -> Path:
    """Export HUMAN assessments of the gate's traces to data/reviews/<gate>_<batch>.parquet and log gate metrics."""
    g = GATES[gate]
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    exp = mlflow.set_experiment(f"{cfg['mlflow']['experiment_prefix']}/{g['experiment']}")
    traces = mlflow.search_traces(experiment_ids=[exp.experiment_id], max_results=5000, return_type="list")
    rows = []
    for t in traces:
        for a in (t.info.assessments or []):
            if getattr(a.source, "source_type", "") == "HUMAN" and a.name in g["schemas"]:
                rows.append({"trace_id": t.info.trace_id, "name": a.name, "value": a.value if hasattr(a, "value") else None})
    df = pd.DataFrame(rows)
    out = Path(cfg["data_dir"]) / "reviews" / f"{gate}_{batch}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    metrics = gate_metrics(gate, df)
    with mlflow.start_run(run_name=f"review-{gate}-{batch}"):
        mlflow.log_metrics({f"gate/{gate}/{k}": v for k, v in metrics.items()})
    print(metrics)
    return out


def _rate(df: pd.DataFrame, name: str, positive) -> float | None:
    s = df[df.name == name].value
    if s.empty:
        return None
    return float(s.map(lambda v: v in positive).mean())


def gate_metrics(gate: str, df: pd.DataFrame) -> dict:
    if df.empty:
        return {}
    m: dict[str, float | None] = {}
    if gate == "G2":
        m["description_faithful_pass"] = _rate(df, "description_faithful", (True, "pass", "yes"))
        bad = df[df.name == "bad_items"].value
        m["traces_with_bad_items"] = float(bad.map(lambda v: bool(v)).mean()) if len(bad) else None
    elif gate == "G3":
        m["label_correct"] = _rate(df, "label_correct", (True, "yes"))
    elif gate == "G5":
        m["reward_agrees"] = _rate(df, "reward_agrees", (True, "yes"))
        m["hacking"] = _rate(df, "hacking", (True, "yes"))
    return {k: v for k, v in m.items() if v is not None}
