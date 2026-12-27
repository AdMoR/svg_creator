"""SFT set from ColorSVG-100K train (disjoint from the rubric seeds, which come from its test split).
Filter (no <text>/<image>, <=16k Qwen tokens memory guard only, renders, non-blank) -> first 10,200 in a fixed shuffle -> Haiku instruction (instruct_svg style).
Output data/sft_cs/all.parquet (seed_id, description, svg, svg_tokens); nested prefixes give the 1k/5k/10k subsets (first 200 after the
trainer's own fixed shuffle are validation)."""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

if __name__ == "__main__":
    from transformers import AutoTokenizer

    from svg_drawer.common.config import load_config
    from svg_drawer.judge.hrubric.build import INSTR, INSTR_PROMPT, _clean
    from svg_drawer.common.seeds.normalize import normalize_svg, round_numbers, ROUND_ATTRS
    from svg_drawer.common.seeds.render import Renderer, png_to_array
    from svg_drawer.generative_svg.teacher.anthropic_client import AnthropicTeacher

    _AT = re.compile(r'(\s(?:%s))="([^"]*)"' % "|".join(sorted(ROUND_ATTRS, key=len, reverse=True)))

    def norm_round(svg):  # normalize, then round geometry numbers to 1 decimal (ColorSVG prints 8+ decimals in a 100-unit viewBox)
        n = normalize_svg(svg)
        return _AT.sub(lambda m: f'{m.group(1)}="{round_numbers(m.group(2))}"', n) if n else None

    MAX_TOK = 16384  # no content cap: only a memory guard for the trainer (drops ~1% of the longest SVGs)
    N = 10**9; LIMIT = int(sys.argv[1])  # annotate at most LIMIT new SVGs
    cfg = load_config(); out = Path(cfg["data_dir"]) / "sft_cs"; out.mkdir(exist_ok=True)
    cand = out / "candidates_rest.parquet"; old = pd.read_parquet(out / "candidates.parquet", columns=["svg"]).svg
    if not cand.exists():
        import gc
        raw = json.load(open("ColorSVG-100K/train.json"))
        raw = [x for x in raw if not re.search(r"<text\b|<image\b|<foreignObject", x["svg"])]
        gc.collect()
        order = np.random.default_rng(0).permutation(len(raw))
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
        rend = Renderer(6, cfg["render"]["size"], cfg["render"]["background"], cfg["render"]["timeout_s"])
        rows = []
        for s0 in range(0, len(order), 1500):
            ch = [raw[i] for i in order[s0:s0 + 1500]]
            norm = [norm_round(x["svg"]) for x in ch]
            ch = [(x["category"], n) for x, n in zip(ch, norm) if n]
            ntok = [len(t) for t in tok([n for _, n in ch], add_special_tokens=False)["input_ids"]]
            ch = [(c, n, t) for (c, n), t in zip(ch, ntok) if t <= MAX_TOK]
            for (c, n, t), p in zip(ch, rend.render_many([n for _, n, _ in ch])):
                if p is not None and png_to_array(p).std() >= 8.0:
                    rows.append({"category": c, "svg": n, "svg_tokens": t, "png": p})
            print("scanned", s0 + 1500, "kept", len(rows), flush=True)
            if len(rows) >= N: break
        rend.close(); del raw
        d = pd.DataFrame(rows[:N]); d = d[~d.svg.isin(set(old))].reset_index(drop=True); d["seed_id"] = [f"cr{i:05d}" for i in range(len(d))]
        d.to_parquet(cand); print("candidates", len(d), flush=True)
    d = pd.read_parquet(cand)
    shard = out / "instructions_rest.jsonl"
    done = {json.loads(l)["seed_id"]: json.loads(l)["description"] for l in shard.read_text().splitlines() if l.strip()} if shard.exists() else {}
    ex_pool = pd.read_parquet(INSTR, columns=["input"]).input.tolist(); rng = np.random.default_rng(1)
    todo = [r for r in d.itertuples() if r.seed_id not in done][:LIMIT]
    exs = {r.seed_id: rng.choice(ex_pool, 8, replace=False).tolist() for r in todo}
    t = AnthropicTeacher(parallel=1)
    isch = {"type": "object", "properties": {"instruction": {"type": "string"}}, "required": ["instruction"]}

    def work(r):
        try:
            return r.seed_id, _clean(t.annotate(r.png, INSTR_PROMPT.format(category=r.category, examples="\n".join(f"- {e}" for e in exs[r.seed_id])), isch)["instruction"])
        except Exception as e:
            return r.seed_id, None
    with ThreadPoolExecutor(10) as ex, open(shard, "a") as fh:
        for k, (sid, ins) in enumerate(ex.map(work, todo), 1):
            if ins:
                fh.write(json.dumps({"seed_id": sid, "description": ins}) + "\n"); fh.flush(); done[sid] = ins
            if k % 500 == 0: print(f"{k}/{len(todo)}", flush=True)
    d = d[d.seed_id.isin(done)].copy(); d["description"] = d.seed_id.map(done)
    d[["seed_id", "description", "svg", "svg_tokens"]].to_parquet(out / "rest.parquet"); print("final", len(d))
