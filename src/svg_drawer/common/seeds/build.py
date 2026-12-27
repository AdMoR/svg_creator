"""svgd seeds build: stream SVG-Stack -> normalize -> filter -> features -> stratify -> split -> parquet + PNGs."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .contact_sheet import build_contact_sheet
from .features import complexity_score, svg_features
from .filter import DropCounter, blank_check, structural_check
from .load import stream_svgstack
from .normalize import normalize_svg, seed_id
from .render import Renderer, png_to_array
from .split import cluster_hashes, phash_int, split_by_cluster


def _tokenizer(name: str):
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(name)
        return lambda s: len(tok(s, add_special_tokens=False)["input_ids"]), name
    except Exception as e:  # network/model unavailable: documented fallback
        print(f"[warn] tokenizer {name} unavailable ({e!r}); using len/3 estimate")
        return lambda s: len(s) // 3, "len/3-estimate"


def build_seeds(cfg: dict, n_candidates: int | None = None, run_id: str | None = None, max_rows: int | None = None,
                exclude_run: str | None = None, shuffle_seed: int | None = None) -> Path:
    """exclude_run: P1 run whose seeds (exact id or pHash within `phash_hamming`) must not appear in this one (e.g. SFT vs GRPO seeds)."""
    sc = dict(cfg["seeds"])
    if shuffle_seed is not None:
        sc["shuffle_seed"] = shuffle_seed
    n_target = n_candidates or sc["n_candidates"]
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(cfg["data_dir"]) / "p1" / run_id
    (out_dir / "renders").mkdir(parents=True, exist_ok=True)
    count_tokens, tok_name = _tokenizer(sc["tokenizer"])
    renderer = Renderer(workers=8, size=cfg["render"]["size"], background=cfg["render"]["background"], timeout_s=cfg["render"]["timeout_s"])
    drops = DropCounter()
    kept: list[dict] = []
    pngs: dict[str, bytes] = {}
    seen_ids: set[str] = set()
    # Over-collect (3x) so tertile stratification has material to sample from.
    collect = n_target * 3
    batch: list[dict] = []

    def process(batch):
        svgs = [b["norm"] for b in batch]
        for b, png in zip(batch, renderer.render_many(svgs)):
            if png is None:
                drops.log("render_fail_or_timeout"); continue
            reason = blank_check(png, sc["min_pixel_std"], sc["min_nonwhite"], sc["max_nonwhite"])
            if reason:
                drops.log(reason); continue
            ntok = count_tokens(b["norm"])
            if ntok > sc["max_tokens"]:
                drops.log("too_many_tokens"); continue
            sid = seed_id(b["norm"])
            if sid in seen_ids:
                drops.log("exact_duplicate"); continue
            seen_ids.add(sid)
            feats = svg_features(b["norm"], png_to_array(png), ntok)
            kept.append({"seed_id": sid, "filename": b["filename"], "svg": b["norm"], "phash": phash_int(png), **feats})
            pngs[sid] = png

    n_rows = 0
    for row in stream_svgstack(sc["dataset"], sc["shuffle_seed"], max_rows or sc["max_stream_rows"]):
        n_rows += 1
        if len(kept) >= collect:
            break
        norm = normalize_svg(row["svg"])
        if norm is None:
            drops.log("xml_parse_or_not_svg"); continue
        r = structural_check(norm)
        if r:
            drops.log(r); continue
        batch.append({"filename": row["filename"], "norm": norm})
        if len(batch) >= 64:
            process(batch); batch = []
    if batch:
        process(batch)
    renderer.close()

    df = pd.DataFrame(kept)
    if df.empty:
        raise RuntimeError(f"no seeds survived filtering: {dict(drops)}")
    if exclude_run:
        ex = pd.read_parquet(Path(cfg["data_dir"]) / "p1" / exclude_run / "seeds.parquet")
        exh = np.array([int(h) for h in ex.phash], dtype=np.uint64)
        def near(h):
            x = np.uint64(h) ^ exh
            return bool((np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1) <= sc["phash_hamming"]).any())
        mask = [(sid in set(ex.seed_id)) or near(h) for sid, h in zip(df.seed_id, df.phash)]
        drops["excluded_overlap_with_" + exclude_run] += int(sum(mask))
        df = df[[not m for m in mask]].reset_index(drop=True)
    # pHash dedup: one per cluster
    clusters = cluster_hashes(df.phash.tolist(), sc["phash_hamming"])
    df["cluster_id"] = clusters
    n_before = len(df)
    df = df.drop_duplicates("cluster_id").reset_index(drop=True)
    drops["phash_near_duplicate"] += n_before - len(df)
    # stratify by complexity tertiles, sample evenly
    df["complexity"] = complexity_score(df)
    df["complexity_bucket"] = pd.qcut(df.complexity.rank(method="first"), 3, labels=["low", "mid", "high"]).astype(str)
    per = n_target // 3
    rng = np.random.default_rng(sc["shuffle_seed"])
    parts = []
    for _, g in df.groupby("complexity_bucket"):
        parts.append(g.iloc[rng.permutation(len(g))[:per]])
    df = pd.concat(parts).reset_index(drop=True)
    df["split"] = split_by_cluster(df.cluster_id.tolist(), tuple(sc["split"]), sc["shuffle_seed"])
    df["phash"] = df.phash.astype(str)  # uint64 safe in parquet
    for sid in df.seed_id:
        (out_dir / "renders" / f"{sid}.png").write_bytes(pngs[sid])
    df.drop(columns=["phash"]).assign(phash=df.phash).to_parquet(out_dir / "seeds.parquet", index=False)
    sheet = build_contact_sheet(df, out_dir / "renders", out_dir / "contact_sheet.html")

    summary = {"run_id": run_id, "stream_rows_read": n_rows, "n_seeds": len(df), "tokenizer": tok_name,
               "drops": dict(drops), "split_counts": df.split.value_counts().to_dict()}
    (out_dir / "summary.json").write_text(__import__("json").dumps(summary, indent=2))
    _log_mlflow(cfg, summary, sheet, out_dir)
    print(summary)
    return out_dir


def _log_mlflow(cfg, summary, sheet, out_dir):
    try:
        import mlflow

        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(f"{cfg['mlflow']['experiment_prefix']}/p1_seeds")
        with mlflow.start_run(run_name=summary["run_id"]):
            mlflow.log_params({f"seeds.{k}": v for k, v in cfg["seeds"].items()})
            mlflow.log_metric("n_seeds", summary["n_seeds"])
            for k, v in summary["drops"].items():
                mlflow.log_metric(f"drop.{k.replace(':', '.')}", v)
            mlflow.log_artifact(str(sheet))
            mlflow.log_artifact(str(out_dir / "summary.json"))
            mlflow.set_tag("data_dir", str(out_dir))
    except Exception as e:
        print(f"[warn] MLflow logging failed: {e!r}")
