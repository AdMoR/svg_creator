"""Teacher-driven variation generators for judge pairs (V1 removal, V2 addition, V3 flip)."""
from __future__ import annotations

from svg_drawer.generative_svg.teacher.client import Teacher, load_prompt
from svg_drawer.generative_svg.teacher.schemas import Statement, Statements
from svg_drawer.generative_svg.teacher.verify import absence_check


def generalize(teacher: Teacher, png: bytes, statement: str) -> str | None:
    """V1: less specific statement; kept only if the teacher verifies it as TRUE."""
    out = teacher.json_call(png, load_prompt("svg.generalize").format(statement=statement), Statement.model_json_schema())["statement"]
    return out if out and teacher.verify(png, out, load_prompt("svg.verify")) else None


def additions(teacher: Teacher, png: bytes, description: str, rubric: list[str]) -> tuple[list[str], int]:
    """V2: new plausible details, kept only if the teacher says they are ABSENT. Returns (kept, n_discarded)."""
    prompt = load_prompt("svg.add_detail").format(description=description, rubric="; ".join(rubric))
    cands = teacher.json_call(png, prompt, Statements.model_json_schema())["statements"]
    kept = [c for c in cands if absence_check(teacher, png, c)]
    return kept, len(cands) - len(kept)


def flip(teacher: Teacher, png: bytes, statement: str) -> str | None:
    """V3: one attribute changed; kept only if absent from the image."""
    out = teacher.json_call(png, load_prompt("svg.flip_detail").format(statement=statement), Statement.model_json_schema())["statement"]
    return out if out and out != statement and absence_check(teacher, png, out) else None
