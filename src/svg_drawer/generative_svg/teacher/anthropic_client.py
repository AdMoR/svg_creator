"""Claude (Anthropic API) backend with the same interface as `Teacher`. Auth: ANTHROPIC_API_KEY, or the `ant auth login` profile (resolved by the SDK)."""
from __future__ import annotations

import base64
import os
from concurrent.futures import ThreadPoolExecutor


class AnthropicTeacher:
    def __init__(self, model: str = "claude-haiku-5-5", parallel: int = 8, thinking: bool = False):
        import anthropic

        self.client = anthropic.Anthropic(max_retries=6, timeout=120)
        self.model, self.parallel = model, parallel

    def _msg(self, png: bytes, text: str):
        return [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png).decode()}},
            {"type": "text", "text": text}]}]

    def annotate(self, png: bytes, prompt: str, schema: dict, temperature: float = 0.3) -> dict:
        r = self.client.messages.create(
            model=self.model, max_tokens=3000, thinking={"type": "disabled"}, messages=self._msg(png, prompt),
            tools=[{"name": "annotation", "description": "Return the annotation.", "input_schema": schema}],
            tool_choice={"type": "tool", "name": "annotation"})
        return next(b.input for b in r.content if b.type == "tool_use")

    def verify(self, png: bytes, statement: str, prompt_template: str) -> bool:
        # Haiku often starts to reason instead of answering one word, so force a yes/no tool call.
        r = self.client.messages.create(
            model=self.model, max_tokens=100, thinking={"type": "disabled"},
            messages=self._msg(png, prompt_template.format(statement=statement)),
            tools=[{"name": "answer", "description": "Whether the statement is true for the image.",
                    "input_schema": {"type": "object", "properties": {"true": {"type": "boolean"}}, "required": ["true"]}}],
            tool_choice={"type": "tool", "name": "answer"})
        return bool(next(b.input for b in r.content if b.type == "tool_use")["true"])

    def verify_many(self, png: bytes, statements: list[str], prompt_template: str) -> list[bool]:
        with ThreadPoolExecutor(self.parallel) as ex:
            return list(ex.map(lambda s: self.verify(png, s, prompt_template), statements))
