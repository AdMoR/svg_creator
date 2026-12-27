"""RULER-style reward (arXiv 2609.25270): instance-aware rubric (6 weighted items, written once from the text instruction) + a frozen
VLM judge that scores the rendered SVG against each item in [0,1]; reward R = sum(w_i s_i) / sum(w_i).

The judge is a llama.cpp server (OpenAI-compatible, Qwen3.8-27B + mmproj) reached over HTTP, so any number of rollouts can be scored
in parallel and the policy trainer needs no judge weights in its own process.
Prompts are a reconstruction of the paper's (Appendix H was not available verbatim)."""
from __future__ import annotations

import base64
import concurrent.futures as cf
import io
import json
import re
import time

import numpy as np
import requests

WEIGHTS = [5, 5, 5, 4, 5, 5]
AXES = ["Semantic Fidelity", "Semantic Fidelity", "Visual Quality", "Visual Quality", "Rendering Style", "Rendering Style"]
BLANK_MSE = 1e-4

RUBRIC_PROMPT = """You write an evaluation rubric for an SVG drawing task. Instruction given to the SVG generator:
"{q}"

Write EXACTLY 6 rubric items specific to THIS instruction, in 3 axes (2 items each):
1-2 Semantic Fidelity: does the drawing show the requested subject and its distinctive parts?
3-4 Visual Quality: silhouette / form refinement, composition and canvas use.
5-6 Rendering Style: rendering finish, style cohesion with what was requested (flat, outline, gradient, palette...).
Each item has a short title, a one-sentence description of what a good drawing shows, and a scoring guide with bands 0.9-1.0 / 0.7-0.8 / 0.4-0.6 / 0.1-0.3 / 0.0 (one short clause each).
Answer with JSON only: {{"items": [{{"title": "...", "description": "...", "guide": "0.9-1.0: ...; 0.7-0.8: ...; 0.4-0.6: ...; 0.1-0.3: ...; 0.0: ..."}}, ...6 items]}}"""

JUDGE_PROMPT = """You are a strict judge of SVG drawings. The drawing (an SVG rendered to an image) was produced for this instruction:
"{q}"

Score the image separately against each of the 6 rubric items below. For each item give a short reason (max 20 words) BEFORE the score, then a satisfaction in [0,1] following the item's guide.
Calibration: 0.9-1.0 only for near-perfect results; a render that is merely not blank or roughly recognizable does not justify more than 0.6.

RUBRIC:
{rubric}

Answer with JSON only: {{"items": [{{"item_index": 1, "title": "...", "reason": "...", "satisfaction": 0.0}}, ...6 items]}}"""


def rubric_text(items: list[dict]) -> str:
    return "\n".join(f"{i + 1}. [{AXES[i]}, weight {WEIGHTS[i]}] {x['title']}: {x['description']}\n   Guide: {x['guide']}" for i, x in enumerate(items))


def parse_json(t: str):
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    try:
        return json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t, flags=re.S)
        return json.loads(m.group(0)) if m else None


def aggregate(scores: list[float]) -> float:
    w = np.asarray(WEIGHTS, float)
    return float((np.clip(np.asarray(scores, float), 0, 1) * w).sum() / w.sum())


def is_blank(png: bytes) -> bool:
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.float32) / 255.0
    return float(((a - 1.0) ** 2).mean()) < BLANK_MSE


class RulerJudge:
    """score_many(pngs, instructions, rubrics) -> list of R in [0,1] (blank render: 0; judge failure: None)."""

    def __init__(self, url: str = "http://127.0.0.1:8098/v1/chat/completions", workers: int = 16, max_tokens: int = 700, timeout: int = 600):
        self.url, self.workers, self.max_tokens, self.timeout = url, workers, max_tokens, timeout

    def _call(self, png: bytes, instruction: str, items: list[dict]) -> tuple[float | None, list[float] | None, str]:
        b64 = base64.b64encode(png).decode()
        body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                                                            {"type": "text", "text": JUDGE_PROMPT.format(q=instruction, rubric=rubric_text(items))}]}],
                "temperature": 0, "max_tokens": self.max_tokens, "chat_template_kwargs": {"enable_thinking": False}}
        txt = ""
        for attempt in range(3):
            try:
                txt = requests.post(self.url, json=body, timeout=self.timeout).json()["choices"][0]["message"]["content"]
                s = [float(x["satisfaction"]) for x in parse_json(txt)["items"]]
                if len(s) == 6:
                    return aggregate(s), s, txt
            except Exception:
                time.sleep(2 * (attempt + 1))
        return None, None, txt

    def score_many(self, pngs: list[bytes], instructions: list[str], rubrics: list[list[dict]], detail: bool = False):
        def one(a):
            png, q, it = a
            if is_blank(png):
                return 0.0, [0.0] * 6, "blank"
            return self._call(png, q, it)
        with cf.ThreadPoolExecutor(self.workers) as ex:
            res = list(ex.map(one, zip(pngs, instructions, rubrics)))
        return res if detail else [r[0] for r in res]
