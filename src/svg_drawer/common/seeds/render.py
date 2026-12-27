"""Single renderer used everywhere (seeds, mutations, policy outputs): resvg, 384px, white bg, 2s timeout.

Rendering runs in a worker process so a hung/pathological SVG can't block the caller.
"""
from __future__ import annotations

import io
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutTimeout
from concurrent.futures.process import BrokenProcessPool

SIZE = 384
BACKGROUND = "#ffffff"
TIMEOUT_S = 2.0


def _render_worker(svg: str, size: int, background: str) -> bytes | None:
    import resvg_py

    try:
        return bytes(resvg_py.svg_to_bytes(svg_string=svg, background=background, width=size, height=size))
    except Exception:
        return None


def render_png(svg: str, size: int = SIZE, background: str = BACKGROUND) -> bytes | None:
    """In-process render (no timeout). Returns PNG bytes or None on failure."""
    return _render_worker(svg, size, background)


class Renderer:
    """Process-pool renderer with a hard per-call timeout. Replaces the pool if a worker hangs."""

    def __init__(self, workers: int = 4, size: int = SIZE, background: str = BACKGROUND, timeout_s: float = TIMEOUT_S):
        self.workers, self.size, self.background, self.timeout_s = workers, size, background, timeout_s
        self._pool: ProcessPoolExecutor | None = None

    def _get_pool(self) -> ProcessPoolExecutor:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn"))
        return self._pool

    def _reset(self) -> None:
        if self._pool is not None:
            for p in list(getattr(self._pool, "_processes", {}).values()):
                p.terminate()
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def render_many(self, svgs: list[str]) -> list[bytes | None]:
        """Render in parallel; each result is None on error/timeout."""
        out: list[bytes | None] = [None] * len(svgs)
        try:
            pool = self._get_pool()
            futs = [pool.submit(_render_worker, s, self.size, self.background) for s in svgs]
        except BrokenProcessPool:
            self._reset()
            return out
        broken = False
        for i, f in enumerate(futs):
            try:
                out[i] = f.result(timeout=self.timeout_s * 4 if i == 0 else self.timeout_s)
            except FutTimeout:
                broken = True
            except Exception:
                broken = broken or False
        if broken:
            self._reset()
        return out

    def render(self, svg: str) -> bytes | None:
        return self.render_many([svg])[0]

    def close(self) -> None:
        self._reset()


def png_to_array(png: bytes):
    import numpy as np
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
