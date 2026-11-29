"""OpenAI-compatible client for llama-server (teacher). Images go as base64 data URLs."""
from __future__ import annotations

import base64
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"


def load_prompt(name: str) -> str:
    """Local source of truth for prompt text (registered to the MLflow registry by `svgd mlflow init`)."""
    return (PROMPT_DIR / f"{name}.md").read_text().strip()


def image_part(png: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


class Teacher:
    def __init__(self, base_url: str, model: str, parallel: int = 2, thinking: bool = False):
        self.client = OpenAI(base_url=base_url, api_key="none", timeout=300)
        self.model, self.parallel, self.thinking = model, parallel, thinking

    def _chat(self, png: bytes, text: str, *, temperature: float, max_tokens: int, response_format: dict | None = None) -> str:
        kw = {}
        if response_format:
            kw["response_format"] = response_format
        r = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": [image_part(png), {"type": "text", "text": text}]}],
            temperature=temperature, max_tokens=max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": self.thinking}},
            **kw,
        )
        return r.choices[0].message.content or ""

    def annotate(self, png: bytes, prompt: str, schema: dict, temperature: float = 0.3) -> dict:
        rf = {"type": "json_schema", "json_schema": {"name": "annotation", "schema": schema, "strict": True}}
        return json.loads(self._chat(png, prompt, temperature=temperature, max_tokens=3000, response_format=rf))

    def json_call(self, png: bytes, prompt: str, schema: dict, temperature: float = 0.7) -> dict:
        rf = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema, "strict": True}}
        return json.loads(self._chat(png, prompt, temperature=temperature, max_tokens=600, response_format=rf))

    def verify(self, png: bytes, statement: str, prompt_template: str) -> bool:
        out = self._chat(png, prompt_template.format(statement=statement), temperature=0.0, max_tokens=2)
        return out.strip().lower().startswith("yes")

    def verify_many(self, png: bytes, statements: list[str], prompt_template: str) -> list[bool]:
        with ThreadPoolExecutor(self.parallel) as ex:
            return list(ex.map(lambda s: self.verify(png, s, prompt_template), statements))
