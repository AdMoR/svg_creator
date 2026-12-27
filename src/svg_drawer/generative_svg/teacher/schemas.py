"""Pydantic models for teacher outputs; the JSON schema is generated from these (constrained decoding)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["object", "count", "color", "shape", "position", "relation", "style", "background"]


class RubricItem(BaseModel):
    id: str = Field(pattern=r"^R\d+$")
    text: str
    category: Category


class Tags(BaseModel):
    visual_complexity: Literal["low", "medium", "high"]
    element_count: Literal["1", "2-3", "4-7", "8-15", "16+"]
    color_complexity: Literal["mono", "2-3", "4-6", "7+", "gradient"]
    spatial_relations: Literal["none", "simple", "complex"]
    style: Literal["glyph_icon", "line_art", "flat_illustration", "logo_emblem", "pattern", "diagram", "detailed_illustration"]
    domain: Literal["animal", "person", "object", "food", "nature", "vehicle", "building", "symbol", "abstract", "ui", "other"]
    abstraction: Literal["figurative", "symbolic", "abstract"]


class Annotation(BaseModel):
    description: str = Field(description="60-200 words, visual only")
    short_prompt: str = Field(description="<= 15 words")
    rubric: list[RubricItem] = Field(min_length=5, max_length=15)
    tags: Tags


def annotation_json_schema() -> dict:
    return Annotation.model_json_schema()


class Statements(BaseModel):
    statements: list[str]


class Statement(BaseModel):
    statement: str
