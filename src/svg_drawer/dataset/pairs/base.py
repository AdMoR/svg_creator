"""Pair generation: one natural sample (prompt + SVG) -> pairs (positive image, negative image) for the same prompt.

Every kind of negative is a subclass of PairGenerator that implements only `generate(sample, ctx)`. The runner (`run_generator`) handles the rest:
resume, rendering cache of the natural SVG, image files, pairs.jsonl / skipped.jsonl, threads, progress. Outputs in data/dataset/pairs/<name>/.

    class MyNegatives(PairGenerator):
        name = "my_negatives"             # registry key, output folder, pair kind in training
        needs_labeler = False             # True if generate() asks the 27B (ctx.labeler)
        def generate(self, sample, ctx) -> list[Pair] | Skip: ...

Pair images are PNG files; `positive` / `negative` are paths relative to the repository root.
"""
from __future__ import annotations

import abc
import concurrent.futures as cf
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from svg_drawer.common.config import ROOT

from ..samples import DATASET_DIR, PAIRS_DIR, Sample

GENERATORS: dict[str, type["PairGenerator"]] = {}
NATURAL_DIR = DATASET_DIR / "natural"
IMAGE_SIZE = 1000


@dataclass
class Pair:
    kind: str
    sample_id: str
    split: str
    positive: str                # PNG path relative to ROOT
    negative: str
    meta: dict = field(default_factory=dict)   # scores, operator, strength, change size ...


@dataclass
class Skip:
    reason: str
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------------------------------------------- labelers
class Labeler(abc.ABC):
    """Scores a drawing for a sample: P(yes) on rubric item 1 (concept readability)."""

    @abc.abstractmethod
    def score(self, png: bytes, sample: Sample) -> float | None: ...


class Judge27B(Labeler):
    """Qwen3.8-27B on llama.cpp :8098, the reference judge: one greedy call, P(yes) = p(yes) / (p(yes) + p(no)) from the top-20 logprobs."""

    def __init__(self, url: str = "http://127.0.0.1:8098/v1/chat/completions"):
        import sys
        sys.path.insert(0, str(ROOT / "scripts/judge"))
        import ruler_peritem as pi
        self.pi, self.url = pi, url

    def score(self, png, sample):
        it = sample.items[0]; pi = self.pi
        body = {"messages": [{"role": "user", "content": [pi.img(png), {"type": "text", "text": pi.Q_PLAIN.format(q=sample.instruction, title=it["title"], description=it["description"], guide=it["guide"])}]}],
                "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 20, "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
        r = pi.post(self.url, body); return pi.p_yes(r) if r else None


class InkLabeler(Labeler):
    """Offline stand-in for tests and dry runs: 0.95 x (1 - share of changed pixels vs the natural render). Not a judgement of readability."""

    def __init__(self): self.ref = {}

    def score(self, png, sample):
        import io
        import numpy as np
        from PIL import Image
        a = np.asarray(Image.open(io.BytesIO(png)).convert("L").resize((128, 128)), float) / 255
        if sample.id not in self.ref: self.ref[sample.id] = a; return .95
        r = self.ref[sample.id]; ink = max(float((r < .93).sum()), 1.)
        return float(max(0., .95 * (1 - (np.abs(a - r) > .1).sum() / ink)))


LABELERS = {"27b": Judge27B, "ink": InkLabeler}


# ----------------------------------------------------------------------------------------------------------------------------------- context
@dataclass
class GenContext:
    out: Path                                    # data/dataset/pairs/<name>
    labeler: Labeler | None = None
    rng: random.Random = field(default_factory=lambda: random.Random(0))
    samples: dict[str, Sample] = field(default_factory=dict)   # every sample by id (for generators that draw on other samples)
    tags: dict[str, dict] = field(default_factory=dict)        # sample id -> tags (1_sample_tagging)
    calls: int = 0                               # labeler calls (for cost reports)

    def natural_png(self, s: Sample) -> tuple[str, bytes] | None:
        """Render of the natural SVG, cached in data/dataset/natural/<id>.png."""
        p = NATURAL_DIR / f"{s.id}.png"
        if not p.exists():
            from svg_drawer.common.seeds.render import render_png
            png = render_png(s.svg, IMAGE_SIZE)
            if not png: return None
            p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(png)
        return str(p.relative_to(ROOT)), p.read_bytes()

    def save(self, name: str, png: bytes) -> str:
        p = self.out / "png" / f"{name}.png"; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(png); return str(p.relative_to(ROOT))

    def label(self, png: bytes, s: Sample) -> float | None:
        if self.labeler is None: raise RuntimeError("this generator needs a labeler (--labeler 27b)")
        self.calls += 1; return self.labeler.score(png, s)


# --------------------------------------------------------------------------------------------------------------------------------- generator
class PairGenerator(abc.ABC):
    name: ClassVar[str] = ""
    needs_labeler: ClassVar[bool] = False

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        if cls.name: GENERATORS[cls.name] = cls

    def __init__(self, **params: Any): self.params = params

    @abc.abstractmethod
    def generate(self, sample: Sample, ctx: GenContext) -> list[Pair] | Skip:
        """Pairs for one sample, or Skip(reason) when the sample cannot give this kind of pair."""

    def describe(self) -> dict: return {"name": self.name, "needs_labeler": self.needs_labeler, **self.params}


def stable_seed(*parts) -> int:
    """Seed that does not change between processes (Python's hash() of a str does)."""
    import zlib
    return zlib.crc32(":".join(map(str, parts)).encode()) & 0xffff


def output_dir(name: str) -> Path: return PAIRS_DIR / name


def run_generator(gen: PairGenerator, samples: list[Sample], ctx: GenContext, threads: int = 1, log_every: int = 200) -> dict:
    """Resumable: samples already in pairs.jsonl or skipped.jsonl are not redone."""
    ctx.out.mkdir(parents=True, exist_ok=True); fp, fs = ctx.out / "pairs.jsonl", ctx.out / "skipped.jsonl"
    done = {json.loads(l)["sample_id"] for f in (fp, fs) if f.exists() for l in f.open()}
    todo = [s for s in samples if s.id not in done]
    (ctx.out / "generator.json").write_text(json.dumps(gen.describe(), indent=1))
    print(f"{gen.name}: {len(todo)} samples to do ({len(done)} done before)", flush=True)
    stats = {"pairs": 0, "samples_with_pairs": 0, "skipped": {}}; t0 = time.time()

    def one(s):
        try: return s, gen.generate(s, ctx)
        except Exception as e: return s, Skip("error", {"error": f"{type(e).__name__}: {e}"[:300]})

    with cf.ThreadPoolExecutor(threads) as ex, fp.open("a") as wp, fs.open("a") as ws:
        for i, (s, res) in enumerate(ex.map(one, todo)):
            if isinstance(res, Skip):
                ws.write(json.dumps({"sample_id": s.id, "reason": res.reason, **res.meta}) + "\n"); stats["skipped"][res.reason] = stats["skipped"].get(res.reason, 0) + 1
            else:
                for p in res: wp.write(json.dumps(asdict(p)) + "\n")
                stats["pairs"] += len(res); stats["samples_with_pairs"] += bool(res)
            if (i + 1) % log_every == 0:
                wp.flush(); ws.flush()
                print(f"{gen.name} {i + 1}/{len(todo)}: {stats['samples_with_pairs']} samples with pairs, {stats['pairs']} pairs, {ctx.calls} labeler calls, "
                      f"{(i + 1) / (time.time() - t0):.2f} samples/s, skipped {stats['skipped']}", flush=True)
    stats.update(seconds=round(time.time() - t0), labeler_calls=ctx.calls, samples=len(todo))
    print(f"{gen.name} done: {json.dumps(stats)}", flush=True); return stats


def load_pairs(name: str) -> list[dict]:
    f = output_dir(name) / "pairs.jsonl"
    return [json.loads(l) for l in f.open()] if f.exists() else []
