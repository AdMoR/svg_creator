"""Verification helpers shared by P2 (rubric verify), P3 (absence checks, mutation labels)."""
from __future__ import annotations

from .client import Teacher, load_prompt


def absence_check(teacher: Teacher, png: bytes, statement: str) -> bool:
    """True iff the teacher says the statement is NOT true for the image (safe to use as a negative)."""
    return not teacher.verify(png, statement, load_prompt("svg.verify"))
