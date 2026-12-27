"""Markdown report: overall + sliced metrics by tag and difficulty bucket."""
from __future__ import annotations

import pandas as pd


def make_report(df: pd.DataFrame, title: str) -> str:
    df = df.assign(style=df.tags.map(lambda t: t["style"]), domain=df.tags.map(lambda t: t["domain"]))
    def tbl(g):
        return g[["r0", "judge_score", "teacher_score", "gap"]].mean().round(3)
    parts = [f"# {title}", "", "## Overall", tbl(df).to_frame("mean").to_markdown()]
    for col in ("difficulty_bucket", "style", "domain"):
        parts += ["", f"## By {col}", df.groupby(col)[["r0", "judge_score", "teacher_score", "gap"]].mean().round(3).to_markdown()]
    return "\n".join(parts)
