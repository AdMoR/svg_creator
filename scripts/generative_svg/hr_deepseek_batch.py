"""Label half of data/sft_cs/subagent38k.parquet with hierarchical rubrics via the OpenRouter
DeepSeek V4.1 Flash batch API.

Optimisations:
- reuse the existing subagent description (skip the instruction-writing pass);
- batch API (about 50% of sync price);
- image URLs served by a local HTTP server behind a Cloudflare quick tunnel (batch needs URLs);
- reasoning disabled for rubric writing and for per-item verification;
- per-item verification (the fast batched verifier accepted too many false items).

Usage:
  python scripts/generative_svg/hr_deepseek_batch.py --tunnel https://xxx.trycloudflare.com --limit 100
  python scripts/generative_svg/hr_deepseek_batch.py --tunnel https://xxx.trycloudflare.com --all
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from svg_drawer.judge.hrubric.build import RUBRIC_PROMPT  # noqa: E402
from svg_drawer.judge.hrubric.schema import (  # noqa: E402
    RUBRIC_SCHEMA,
    normalise,
    prune,
    valid_final,
)

API = "https://openrouter.ai/api/v1"
MODEL = "deepseek/deepseek-v4.1-flash-1017"
PROVIDER = {"only": ["sail-research"]}
RUBRIC_SCHEMA_WRAP = {
    "type": "object",
    "properties": {"items": RUBRIC_SCHEMA["properties"]["items"]},
    "required": ["items"],
    "additionalProperties": False,
}
VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "reason": {"type": "string"},
                    "true": {"type": "boolean"},
                },
                "required": ["id", "reason", "true"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


def log(msg: str, path: Path) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with path.open("a") as fh:
        fh.write(line + "\n")


class BatchClient:
    def __init__(self, run_dir: Path):
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise SystemExit("OPENROUTER_API_KEY is not set")
        self.h = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self.s = requests.Session()
        self.run_dir = run_dir
        self.log_path = run_dir / "run.log"

    def _post(self, path: str, body: dict, timeout: int = 180) -> requests.Response:
        for attempt in range(5):
            r = self.s.post(f"{API}{path}", headers=self.h, json=body, timeout=timeout)
            if r.status_code < 500:
                return r
            log(f"submit {r.status_code}, retry {attempt + 1}", self.log_path)
            time.sleep(5 * (attempt + 1))
        return r

    def _get(self, path: str, params: dict | None = None, timeout: int = 120) -> requests.Response:
        for attempt in range(5):
            r = self.s.get(f"{API}{path}", headers=self.h, params=params, timeout=timeout)
            if r.status_code < 500:
                return r
            log(f"get {r.status_code}, retry {attempt + 1}", self.log_path)
            time.sleep(5 * (attempt + 1))
        return r

    def submit(self, requests_: list[dict], name: str) -> dict:
        body = {
            "endpoint": "/v1/chat/completions",
            "model": MODEL,
            "provider": PROVIDER,
            "requests": requests_,
        }
        r = self._post("/batches", body)
        if r.status_code >= 300:
            raise RuntimeError(f"{name}: submit failed {r.status_code}: {r.text[:1000]}")
        b = r.json()
        (self.run_dir / name).with_suffix(".batch.json").write_text(json.dumps(b, indent=2))
        log(f"{name}: submitted {len(requests_)} requests -> {b['id']}", self.log_path)
        return b

    def wait(self, batch: dict, name: str, timeout: float = 6 * 3600) -> dict:
        bid = batch["id"]
        t0 = time.time()
        last = None
        while time.time() - t0 < timeout:
            r = self._get(f"/batches/{bid}")
            if r.status_code == 404 and time.time() - t0 < 30:
                time.sleep(3)
                continue
            r.raise_for_status()
            j = r.json()
            status = j.get("status")
            counts = j.get("request_counts")
            if (status, counts) != last:
                log(f"{name}: {status} {counts} {j.get('error') or ''}", self.log_path)
                last = (status, counts)
            if status in ("completed", "failed", "expired", "cancelled"):
                (self.run_dir / name).with_suffix(".final.json").write_text(json.dumps(j, indent=2))
                return j
            time.sleep(10)
        raise TimeoutError(f"{name}: batch {bid} did not finish")

    def results(self, batch: dict, name: str) -> list[dict]:
        bid = batch["id"]
        rows: list[dict] = []
        cursor = None
        while True:
            params = {"limit": 500}
            if cursor:
                params["cursor"] = cursor
            r = self._get(f"/batches/{bid}/results", params=params)
            if r.status_code == 409:
                time.sleep(5)
                continue
            r.raise_for_status()
            page = r.json()
            rows.extend(page.get("data", []))
            if not page.get("has_more") or not page.get("next_cursor"):
                break
            cursor = page["next_cursor"]
        (self.run_dir / name).with_suffix(".results.json").write_text(json.dumps(rows))
        log(f"{name}: {len(rows)} result rows", self.log_path)
        return rows


def content(row: dict | None):
    if not row:
        return None, "missing"
    if row.get("error"):
        return None, row["error"]
    try:
        body = row["response"]["body"]
        txt = body["choices"][0]["message"].get("content")
        if not txt:
            return None, f"empty content ({body['choices'][0].get('finish_reason')})"
        return json.loads(txt), None
    except Exception as exc:  # noqa: BLE001
        return None, repr(exc)


def make_req(cid: str, content_parts: list[dict], schema: dict, max_tokens: int, reasoning: str):
    return {
        "custom_id": cid,
        "body": {
            "model": MODEL,
            "max_tokens": max_tokens,
            "temperature": 0,
            "reasoning": {"effort": reasoning, "exclude": True},
            "messages": [{"role": "user", "content": content_parts}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "out", "strict": True, "schema": schema},
            },
        },
    }


def image_part(tunnel: str, seed_id: str) -> dict:
    return {"type": "image_url", "image_url": {"url": f"{tunnel.rstrip('/')}/{seed_id}.png"}}


def rubric_request(row, tunnel: str) -> dict:
    return make_req(
        f"rub_{row.seed_id}",
        [
            {"type": "text", "text": RUBRIC_PROMPT.format(instruction=row.description)},
            image_part(tunnel, row.seed_id),
        ],
        RUBRIC_SCHEMA_WRAP,
        1800,
        "none",
    )


def verify_request(seed_id: str, items: list[dict], tunnel: str) -> dict:
    stmts = "\n".join(f"{k + 1}. {it['text']}" for k, it in enumerate(items))
    prompt = (
        "Look at the image. For each numbered statement, check it against the image and give a "
        "one-sentence reason, then answer true only if the statement is fully correct for the image. "
        "Check every statement independently. Statements:\n" + stmts
    )
    return make_req(
        f"ver_{seed_id}",
        [{"type": "text", "text": prompt}, image_part(tunnel, seed_id)],
        VERIFY_SCHEMA,
        1200,
        "none",
    )


def chunked(seq: list, n: int):
    for i in range(0, len(seq), n):
        yield i // n, seq[i : i + n]


def run(args) -> None:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"
    df = pd.read_parquet(ROOT / "data/sft_cs/subagent38k.parquet")
    if args.all:
        seeds = df.sample(n=len(df) // 2, random_state=0).reset_index(drop=True)
    else:
        seeds = df.sample(n=min(args.limit, len(df)), random_state=42).reset_index(drop=True)
    if args.seed_offset:
        seeds = seeds.iloc[args.seed_offset :].reset_index(drop=True)
    seeds[["seed_id", "description", "svg"]].to_parquet(run_dir / "seeds.parquet")
    log(f"run {run_dir}: {len(seeds)} seeds", log_path)

    client = BatchClient(run_dir)
    tunnel = args.tunnel

    # 1. rubrics ---------------------------------------------------------------
    rub_done: dict[str, list] = {}
    rub_path = run_dir / "rubrics.jsonl"
    if rub_path.exists():
        for line in rub_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("status") == "ok" and rec.get("items"):
                    rub_done[rec["seed_id"]] = rec["items"]
    log(f"rubrics: {len(rub_done)} cached", log_path)
    for attempt in range(3):
        todo = [r for r in seeds.itertuples() if r.seed_id not in rub_done]
        if not todo:
            break
        shard_size = args.rubric_shard if attempt == 0 else max(20, args.rubric_shard // 5)
        log(f"rubrics attempt {attempt}: {len(todo)} to do, shard {shard_size}", log_path)
        for shard, part in chunked(todo, shard_size):
            if not part:
                continue
            name = f"rubric_a{attempt}_{shard:03d}"
            reqs = [rubric_request(r, tunnel) for r in part]
            batch = client.submit(reqs, name)
            client.wait(batch, name)
            rows = client.results(batch, name)
            by = {x["custom_id"]: x for x in rows}
            n_ok = 0
            with rub_path.open("a") as fh:
                for r in part:
                    c, err = content(by.get(f"rub_{r.seed_id}"))
                    if not c:
                        log(f"rubric bad {r.seed_id}: {err}", log_path)
                        fh.write(json.dumps({"seed_id": r.seed_id, "status": "bad", "err": str(err)}) + "\n")
                        continue
                    items = normalise([{**x, "text": x["text"].strip()} for x in c["items"]])
                    if not items:
                        log(f"rubric normalise failed {r.seed_id}", log_path)
                        fh.write(json.dumps({"seed_id": r.seed_id, "status": "bad_tree"}) + "\n")
                        continue
                    fh.write(json.dumps({"seed_id": r.seed_id, "status": "ok", "items": items}) + "\n")
                    rub_done[r.seed_id] = items
                    n_ok += 1
            log(f"rubrics {name}: {n_ok}/{len(part)} ok, total {len(rub_done)}", log_path)
        log(f"rubrics shard {shard}: done, total ok {len(rub_done)}", log_path)

    # 2. per-seed verification (one image, all statements, one-sentence reason each)
    ver_path = run_dir / "verdicts.jsonl"
    verdicts: dict[str, list[bool]] = {}
    if ver_path.exists():
        for line in ver_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            verdicts[rec["seed_id"]] = rec["verdicts"]
    todo_v = [sid for sid in rub_done if sid not in verdicts]
    log(f"verify: {len(verdicts)} seeds cached, {len(todo_v)} to do", log_path)
    for attempt in range(3):
        if not todo_v:
            break
        shard_size = args.verify_shard if attempt == 0 else max(20, args.verify_shard // 5)
        log(f"verify attempt {attempt}: {len(todo_v)} seeds, shard {shard_size}", log_path)
        for shard, part in chunked(todo_v, shard_size):
            reqs = [verify_request(sid, rub_done[sid], tunnel) for sid in part]
            name = f"verify_a{attempt}_{shard:03d}"
            batch = client.submit(reqs, name)
            client.wait(batch, name)
            rows = client.results(batch, name)
            by = {x["custom_id"]: x for x in rows}
            newly: dict[str, list[bool]] = {}
            for sid in part:
                c, err = content(by.get(f"ver_{sid}"))
                if not c:
                    log(f"verify bad {sid}: {err}", log_path)
                    continue
                try:
                    m = {int(v["id"]): bool(v["true"]) for v in c["verdicts"]}
                except Exception as exc:  # noqa: BLE001
                    log(f"verify parse bad {sid}: {exc}", log_path)
                    continue
                newly[sid] = [m.get(k + 1, False) for k in range(len(rub_done[sid]))]
            with ver_path.open("a") as fh:
                for sid, vals in newly.items():
                    fh.write(json.dumps({"seed_id": sid, "verdicts": vals}) + "\n")
                    verdicts[sid] = vals
            log(
                f"verify {name}: done, {len(newly)}/{len(part)} ok, "
                f"total {len(verdicts)}",
                log_path,
            )
        todo_v = [sid for sid in rub_done if sid not in verdicts]
    if todo_v:
        log(f"verify: {len(todo_v)} seeds still missing after retries", log_path)

    # 3. finalize -------------------------------------------------------------
    recs = []
    for r in seeds.itertuples():
        items = rub_done.get(r.seed_id)
        vals = verdicts.get(r.seed_id)
        rec = {"seed_id": r.seed_id, "description": r.description}
        if not items:
            rec["status"] = "bad_tree"
            recs.append(rec)
            continue
        if vals is None or len(vals) != len(items):
            rec["status"] = "no_verify"
            recc = rec
            recs.append(rec)
            continue
        kept = prune(items, vals)
        rec.update(
            status="ok" if valid_final(kept) else "too_few",
            n_generated=len(items),
            dropped=[it["text"] for it, ok in zip(items, vals) if not ok],
            rubric=kept,
            statements=[it["text"] for it in kept],
            levels=[it["level"] for it in kept],
            parents=[it["parent_idx"] for it in kept],
        )
        recs.append(rec)
    out = pd.DataFrame(recs)
    out.to_parquet(run_dir / "labels.parquet", index=False)
    ok = out[out.status == "ok"].copy()
    ok.to_parquet(run_dir / "labels_ok.parquet", index=False)
    log(f"final: {len(out)} rows, {len(ok)} ok, {out.status.value_counts().to_dict()}", log_path)
    log(f"mean items kept (ok): {ok.statements.map(len).mean():.2f}", log_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tunnel", required=True, help="public base URL serving <seed_id>.png")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--all", action="store_true", help="use the deterministic half (18,987 rows)")
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--run-dir", default="data/sft_cs/rubrics_ds_20261130")
    p.add_argument("--rubric-shard", type=int, default=500)
    p.add_argument("--verify-shard", type=int, default=500)
    run(p.parse_args())
