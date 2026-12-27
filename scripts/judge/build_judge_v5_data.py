"""Judge data v5 = v4 pairs + V10 noise pairs (noisy render -> yes, clean render of the same SVG -> no) -> data/p3/v5; plus a clean ColorSVG false-positive set.
Run from a file (renderer uses spawn)."""
import random
from pathlib import Path
import pandas as pd
from svg_drawer.judge.noise import NEG_STATEMENTS, add_noise, blank_noise, KINDS
from svg_drawer.common.seeds.render import Renderer

PARAPHRASE = [NEG_STATEMENTS["speckle"],
              "The image is covered with random speckle noise: many tiny dots or particles scattered around.",
              "There are many small stray specks or dust-like particles spread over the image that do not belong to the drawing."]
N_TRAIN, N_VAL, N_TEST, N_BLANK, N_FP = 5200, 400, 400, 450, 10000

def main():
    out = Path("data/p3/v5"); img = Path("data/p3/v5_noise"); img.mkdir(parents=True, exist_ok=True); out.mkdir(exist_ok=True)
    a = pd.read_parquet("data/sft_cs/all50k_clean.parquet"); b = pd.read_parquet("data/sft_cs/subagent38k.parquet")
    b = b[~b.svg_also_in_50k & ~b.repeat_within_38k]
    b = b[~b.svg.isin(set(a.svg))]
    a = a.drop_duplicates("svg"); a = a[a.svg_tokens.astype(int) < 8000]; b = b[b.svg_tokens.astype(int) < 8000]
    src = a.sample(N_TRAIN + N_VAL + N_TEST, random_state=0).reset_index(drop=True)
    src["split"] = ["train"] * N_TRAIN + ["val"] * N_VAL + ["test"] * N_TEST
    fp = b.sample(N_FP, random_state=0).reset_index(drop=True)          # disjoint from every judge-training SVG
    ref = pd.read_parquet("data/hr/seeds.parquet")                       # ColorSVG test-file SVGs (the 1,000 rubric seeds)
    rng = random.Random(7); rows = []; jobs = []                         # (path, svg)
    for i, r in src.iterrows():
        clean = f"{r.seed_id}_c"; noisy = f"{r.seed_id}_n"
        s, m = add_noise(r.svg, rng, n=int(round(__import__("math").exp(rng.uniform(__import__("math").log(30), __import__("math").log(500))))))
        jobs += [(img / f"{clean}.png", r.svg), (img / f"{noisy}.png", s)]
        for lab, name, mut in ((True, noisy, f"{m['kind']}:{m['n']}"), (False, clean, None)):
            rows.append(dict(seed_id=r.seed_id, split=r.split, image_path=str(img / f"{name}.png"), image_kind="noise_overlay", statement=rng.choice(PARAPHRASE if r.split == "train" else PARAPHRASE[:1]),
                             label=lab, variation_type="V10", category="noise", source_trace_id=None, mutation=mut, pair_id=f"noise-{name}", image_seed_id=r.seed_id))
    for j in range(N_BLANK):      # noise on an empty canvas
        sp = "train" if j < 350 else ("val" if j < 400 else "test"); s, m = blank_noise(rng, n=rng.randint(30, 400)); name = f"blank{j}"
        jobs.append((img / f"{name}.png", s))
        rows.append(dict(seed_id=name, split=sp, image_path=str(img / f"{name}.png"), image_kind="noise_overlay", statement=rng.choice(PARAPHRASE if sp == "train" else PARAPHRASE[:1]),
                         label=True, variation_type="V10", category="noise", source_trace_id=None, mutation=f"blank:{m['kind']}:{m['n']}", pair_id=f"noise-{name}", image_seed_id=None))
    fpd = Path("data/p3/v5_clean_fp"); fpd.mkdir(exist_ok=True)
    fprows = [(f"{r.seed_id}", fpd / f"{r.seed_id}.png", r.svg) for r in fp.itertuples()] + [(f"ref_{r.seed_id}", fpd / f"ref_{r.seed_id}.png", r.svg) for r in ref.itertuples()]
    jobs += [(p, s) for _, p, s in fprows]
    rend = Renderer(8, 384, "#ffffff", 4.0); done = 0
    for k in range(0, len(jobs), 400):
        ch = jobs[k:k + 400]; pngs = rend.render_many([s for _, s in ch])
        for (p, _), png in zip(ch, pngs):
            if png: p.write_bytes(png)
    rend.close()
    ok = lambda p: Path(p).exists()
    new = pd.DataFrame(rows); new = new[new.image_path.map(ok)]
    new = new[new.seed_id.isin(set(new[new.label].seed_id) & set(new[~new.label].seed_id)) | new.seed_id.str.startswith("blank")]   # keep complete clean/noisy pairs
    pd.DataFrame([dict(seed_id=s, image_path=str(p)) for s, p, _ in fprows if p.exists()]).to_parquet(out / "fp_clean_set.parquet")
    base = pd.read_parquet("data/p3/v4/pairs_balanced.parquet")           # v4 data kept as is (same mix); V10 pairs added on top
    rb = pd.concat([base, new], ignore_index=True).sample(frac=1, random_state=0).reset_index(drop=True)
    rb.to_parquet(out / "pairs_balanced.parquet", index=False); rb.to_parquet(out / "pairs.parquet", index=False)
    print(len(new), "new pairs;", len(pd.read_parquet(out / "fp_clean_set.parquet")), "fp images;", len(rb), "balanced"); print(rb.groupby(["split", "variation_type"]).size().unstack(0))

if __name__ == "__main__":
    main()
