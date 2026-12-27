"""HTML contact sheet for gate G1 (self-contained: thumbnails inlined as base64)."""
from __future__ import annotations

import base64
import html
from pathlib import Path


def build_contact_sheet(df, renders_dir: Path, out: Path, n: int = 200, seed: int = 0) -> Path:
    sub = df.sample(min(n, len(df)), random_state=seed)
    cells = []
    for _, r in sub.iterrows():
        b64 = base64.b64encode((renders_dir / f"{r.seed_id}.png").read_bytes()).decode()
        meta = (f"{r.seed_id} · {r.split} · el={r.n_elements} cmds={r.n_path_cmds} col={r.n_colors} "
                f"tok={r.svg_tokens} bucket={r.complexity_bucket}")
        cells.append(f'<figure><img src="data:image/png;base64,{b64}" width="192" height="192"><figcaption>{html.escape(meta)}</figcaption></figure>')
    page = ("<!doctype html><meta charset=utf-8><title>G1 contact sheet</title>"
            "<style>body{font:12px sans-serif;background:#fafafa}figure{display:inline-block;margin:6px;width:192px;vertical-align:top}"
            "figcaption{word-break:break-all;color:#444}img{background:#fff;border:1px solid #ccc}</style>"
            f"<h2>G1: mark keep/drop for each seed (pass if >= 90% keepable). {len(sub)} random seeds.</h2>" + "".join(cells))
    out.write_text(page)
    return out
