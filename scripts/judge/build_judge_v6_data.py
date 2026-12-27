"""Judge data v6 = v5 pairs + V11 random-path 'chaos' pairs (second negative rubric) -> data/p3/v6.
Chaos kinds in TRAIN: poly, bezier, mixed, scramble. `scribble` is held out of train/val and appears only in test (unseen-kind generalisation)."""
import random
from pathlib import Path
import pandas as pd
from svg_drawer.judge.noise import NEG_STATEMENTS, add_rand
from svg_drawer.common.seeds.render import Renderer

ST = NEG_STATEMENTS["chaos"]
PARA = [ST, "The picture is a jumble of random overlapping coloured shapes and shards with no recognisable subject.",
        "The drawing looks like random garbled geometry: unrelated polygons and curves scattered and layered chaotically."]
TRAIN_KINDS = ("poly", "bezier", "mixed", "scramble"); ALL_KINDS = TRAIN_KINDS + ("scribble",)

def main():
    v5 = Path("data/p3/v5"); out = Path("data/p3/v6"); img = Path("data/p3/v6_chaos"); img.mkdir(parents=True, exist_ok=True); out.mkdir(exist_ok=True)
    a = pd.read_parquet("data/sft_cs/all50k_clean.parquet").drop_duplicates("svg"); a = a[a.svg_tokens.astype(int) < 8000]
    src = a.sample(6000, random_state=0).reset_index(drop=True); src["split"] = ["train"] * 5200 + ["val"] * 400 + ["test"] * 400   # same split as v5
    rng = random.Random(11); rows, jobs = [], []
    def row(sid, sp, name, lab, kind, n, st, vt="V11"):
        return dict(seed_id=sid, split=sp, image_path=str(img / f"{name}.png") if name else None, image_kind="chaos_overlay", statement=st, label=lab, variation_type=vt,
                    category="noise", source_trace_id=None, mutation=f"{kind}:{n}", pair_id=f"chaos-{name}", image_seed_id=sid)
    for i, r in src.iterrows():
        kinds = ALL_KINDS if r.split == "test" else TRAIN_KINDS; kind = rng.choice(kinds)
        pure = kind != "scramble" and rng.random() < 0.35
        s, m = add_rand(None if pure else r.svg, rng, kind); name = f"{r.seed_id}_x"; jobs.append((img / f"{name}.png", s))
        st = rng.choice(PARA) if r.split == "train" else ST
        rows.append(row(r.seed_id, r.split, name, True, m["kind"], m["n"], st))
        rows.append(dict(row(r.seed_id, r.split, None, False, "clean", 0, st), image_path=f"data/p3/v5_noise/{r.seed_id}_c.png", pair_id=f"chaos-{r.seed_id}_c"))   # clean render of the same SVG -> no
    rend = Renderer(8, 384, "#ffffff", 4.0)
    for k in range(0, len(jobs), 400):
        ch = jobs[k:k + 400]; pngs = rend.render_many([s for _, s in ch])
        for (p, _), png in zip(ch, pngs):
            if png: p.write_bytes(png)
    rend.close()
    new = pd.DataFrame(rows); new = new[new.image_path.map(lambda p: Path(p).exists())]
    # cross pairs: the two negative rubrics must stay independent
    v5p = pd.read_parquet(v5 / "pairs_balanced.parquet"); sp = v5p[(v5p.variation_type == "V10") & v5p.label & (v5p.split == "train")].sample(1500, random_state=0)
    cross1 = sp.assign(statement=[rng.choice(PARA) for _ in range(len(sp))], label=False, variation_type="V12", pair_id=lambda x: "x2-" + x.pair_id)          # speckle image asked chaos -> no
    ch_tr = new[new.label & (new.split == "train")].sample(1500, random_state=0)
    cross2 = ch_tr.assign(statement=[rng.choice(v5p[v5p.variation_type == "V10"].statement.unique().tolist()) for _ in range(len(ch_tr))], label=False, variation_type="V12", pair_id=lambda x: "x1-" + x.pair_id)
    rb = pd.concat([v5p, new, cross1, cross2], ignore_index=True).sample(frac=1, random_state=0).reset_index(drop=True)
    rb.to_parquet(out / "pairs_balanced.parquet", index=False); rb.to_parquet(out / "pairs.parquet", index=False)
    print(len(new), "chaos pairs;", len(rb), "total"); print(rb.groupby(["split", "variation_type"]).size().unstack(0))

if __name__ == "__main__":
    main()
