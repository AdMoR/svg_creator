"""data/sft_cs/all50k.parquet -> all50k_clean.parquet: same format and precision, empty path segments removed.
A segment is empty when every point equals the current point (arc: ends where it starts); sub-paths / paths that then draw nothing are dropped."""
import re

import numpy as np
import pandas as pd

NARGS = {"M": 2, "L": 2, "C": 6, "A": 7}


def clean_d(d: str) -> tuple[str, int]:
    assert not re.search(r"(?![MLCAZ])[A-DF-Za-df-z]", d), d[:200]
    segs, cur, start, removed = [], None, None, 0
    for c, args in re.findall(r"([MLCAZ])([^MLCAZ]*)", d):
        if c == "Z":
            segs.append(("Z", [])); cur = start; continue
        t = args.split(); n = NARGS[c]; assert t and len(t) % n == 0, (c, args[:100])
        for i in range(0, len(t), n):
            a = t[i:i + n]; cmd = "L" if c == "M" and i else c
            end = (float(a[-2]), float(a[-1]))
            if cmd == "M":
                cur = start = end
            else:
                pts = [(float(a[j]), float(a[j + 1])) for j in (0, 2, 4)] if cmd == "C" else [end]
                if all(p == cur for p in pts):
                    removed += 1; continue
                cur = end
            segs.append((cmd, a))
    out, i = [], 0
    while i < len(segs):  # sub-path = M ... up to the next M; drop it if only M / Z are left
        j = i + 1
        while j < len(segs) and segs[j][0] != "M":
            j += 1
        if any(c not in "MZ" for c, _ in segs[i:j]):
            out += segs[i:j]
        else:
            removed += 1
        i = j
    return (d, 0) if not removed else (" ".join(c + " ".join(a) for c, a in out), removed)


def clean_svg(svg: str) -> tuple[str, int]:
    tot = 0

    def path(m):
        nonlocal tot
        el = m.group(0); dm = re.search(r'\sd="([^"]*)"', el)
        new, n = clean_d(dm.group(1)); tot += n
        return el if not n else ("" if not new else el[:dm.start(1)] + new + el[dm.end(1):])

    return re.sub(r"<path\b[^>]*/>", path, svg), tot


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from svg_drawer.common.config import load_config
    from svg_drawer.common.seeds.render import Renderer, png_to_array

    d = pd.read_parquet("data/sft_cs/all50k.parquet"); old = d.svg.tolist()
    res = [clean_svg(s) for s in old]; d["svg"] = [s for s, _ in res]; n = np.array([k for _, k in res])
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B"); before = d.svg_tokens.sum()
    d["svg_tokens"] = [len(i) for i in tok(d.svg.tolist(), add_special_tokens=False)["input_ids"]]
    drawn = d.svg.str.contains("<path")
    print(f"rows {len(d)}  svgs changed {(n > 0).sum()}  removed {n.sum()}  tokens {before} -> {d.svg_tokens.sum()}  "
          f"empty descriptions {(d.description.fillna('').str.strip() == '').sum()}  svgs left without any path {(~drawn).sum()}", flush=True)
    d = d[drawn & (d.description.fillna("").str.strip() != "")]
    d.to_parquet("data/sft_cs/all50k_clean.parquet"); print("written", len(d), flush=True)
    print("segments still removable:", sum(clean_svg(s)[1] for s in d.svg))
    cfg = load_config(); idx = np.flatnonzero(n > 0)
    idx = np.random.default_rng(0).choice(idx, min(3000, len(idx)), replace=False); new = [res[i][0] for i in idx]
    r = Renderer(6, cfg["render"]["size"], cfg["render"]["background"], cfg["render"]["timeout_s"])
    same = comp = 0; worst = 0
    for s in range(0, len(idx), 500):
        for x, y in zip(r.render_many([old[i] for i in idx[s:s + 500]]), r.render_many(new[s:s + 500])):
            if x is None or y is None: continue
            m = int(np.abs(png_to_array(x).astype(np.int16) - png_to_array(y).astype(np.int16)).max()); comp += 1; same += m == 0; worst = max(worst, m)
    r.close(); print(f"render check on changed svgs: compared {comp} identical {same} largest pixel diff {worst}")
