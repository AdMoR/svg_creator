"""Second opinion on the teacher: Claude Haiku verifies the same (render, rubric item) pairs as the 27B teacher on runs 3/4 outputs."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from svg_drawer.generative_svg.teacher.anthropic_client import AnthropicTeacher
from svg_drawer.generative_svg.teacher.client import load_prompt

t = AnthropicTeacher(); vp = load_prompt("svg.verify"); rows = []
jobs = []
for run in ["run3", "run4"]:
    o = pd.read_parquet(f"data/p6/{run}/outputs.parquet").reset_index(drop=True)
    for i, r in o.iterrows():
        if r.r0:
            jobs.append((run, i, r, Path(f"data/p6/{run}/renders/{i}.png").read_bytes()))
def work(j):
    run, i, r, png = j
    return run, i, r, t.verify_many(png, list(r.rubric), vp)
with ThreadPoolExecutor(6) as ex:
    for run, i, r, hv in ex.map(work, jobs):
        for k, (s, th, h) in enumerate(zip(r.rubric, r.teacher_items, hv)):
            rows.append(dict(run=run, row=i, seed_id=r.seed_id, model=r.model, item=k, statement=s, teacher=bool(th), haiku=bool(h)))
Path("data/analysis").mkdir(exist_ok=True)
pd.DataFrame(rows).to_parquet("data/analysis/teacher_vs_haiku.parquet"); print(len(rows))
