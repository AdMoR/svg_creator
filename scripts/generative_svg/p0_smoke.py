"""P0 smoke test + throughput: one seed -> render -> annotate -> verify, traced in MLflow (experiment p0_setup).

Run with the teacher up: scripts/generative_svg/serve_teacher.sh && python scripts/generative_svg/p0_smoke.py --p1-run v1
Check in the MLflow UI that the image is visible in the LLM span input (plan section 9, item 4).
"""
import argparse, subprocess, time
from pathlib import Path

import mlflow
import pandas as pd

from svg_drawer.common.config import load_config
from svg_drawer.generative_svg.teacher.annotate import annotate_seed
from svg_drawer.generative_svg.teacher.client import Teacher, load_prompt
from svg_drawer.generative_svg.teacher.schemas import annotation_json_schema

ap = argparse.ArgumentParser(); ap.add_argument("--p1-run", default="v1"); ap.add_argument("--n", type=int, default=3)
a = ap.parse_args()
cfg = load_config(); tc = cfg["teacher"]
mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"]); mlflow.set_experiment(f"{cfg['mlflow']['experiment_prefix']}/p0_setup")
mlflow.openai.autolog()
t = Teacher(tc["base_url"], tc["model"], tc["parallel"])
seeds = pd.read_parquet(Path(cfg["data_dir"]) / "p1" / a.p1_run / "seeds.parquet").head(a.n)
with mlflow.start_run(run_name="smoke"):
    times = []
    for r in seeds.itertuples():
        png = (Path(cfg["data_dir"]) / "p1" / a.p1_run / "renders" / f"{r.seed_id}.png").read_bytes()
        t0 = time.time()
        with mlflow.start_span(name="annotate_seed") as sp:
            res = annotate_seed(t, png, load_prompt("svg.annotate"), load_prompt("svg.verify"), annotation_json_schema(), 0.3)
            sp.set_outputs(res)
        times.append(time.time() - t0)
        print(r.seed_id, f"{times[-1]:.1f}s", None if res is None else len(res["rubric"]))
    mlflow.log_metric("sec_per_seed", sum(times) / len(times))
    vram = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    mlflow.log_metric("vram_used_mib", float(vram.splitlines()[0]))
