"""Shared pieces of the judge-comparison study (ideas 1-3): samples, Qwen4 client, rendering, paths."""
from __future__ import annotations

import base64, json, re
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[4]
CMP = ROOT / "data" / "judge_cmp"
QWEN4 = "http://127.0.0.1:8099/v1/chat/completions"
MAX_CHARS = 9000  # reference SVGs longer than this are excluded (code-judge context, Qwen4 prompt time)


def load_samples(split: str | None = None) -> pd.DataFrame:
    """hr rubric samples (ColorSVG-100K test file) with reference SVG, short enough for all judges."""
    d = pd.read_parquet(ROOT / "data/hr/dataset.parquet")
    s = pd.read_parquet(ROOT / "data/hr/seeds.parquet")[["seed_id", "svg"]]
    d = d.merge(s, on="seed_id")
    d = d[(d.split == "test") | (d.svg.str.len() <= MAX_CHARS)].reset_index(drop=True)  # test split is uncapped (500 samples)
    return d if split is None else d[d.split == split].reset_index(drop=True)


def items(row) -> list[dict]:
    return [{"idx": i, "level": int(l), "parent": int(p), "text": t} for i, (t, p, l) in enumerate(zip(row.statements, row.parents, row.levels))]


def descendants(parents) -> list[set]:
    n = len(parents); out = [set() for _ in range(n)]
    for i in range(n):
        p = parents[i]
        while p >= 0:
            out[p].add(i); p = parents[p]
    return out


def qwen4(messages, max_tokens=800, temperature=0.0, json_mode=False, timeout=1800) -> str:
    body = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}}
    r = requests.post(QWEN4, json=body, timeout=timeout).json()
    return r["choices"][0]["message"]["content"].strip()


def img_part(png: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


def parse_json(t: str):
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    try:
        return json.loads(t)
    except Exception:
        m = re.search(r"[\[{].*[\]}]", t, flags=re.S)
        return json.loads(m.group(0)) if m else None


Q4_N = 150          # Qwen4 judges (slow) only grade the first Q4_N test samples that have a variation
VAR_MAX_CHARS = 18000   # Qwen4 variation prompts only for SVGs up to this size (context)


def q4_set() -> list[str]:
    ids = []
    for l in (CMP / "var" / "test.jsonl").open():
        o = json.loads(l)
        if any(v["ok"] for v in o["variations"]): ids.append(o["seed_id"])
    return ids[:Q4_N]
