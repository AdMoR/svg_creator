"""Judge data v7 = v6 + V13 'unrecognisable few random shapes' (third negative rubric) -> data/p3/v7.
 yes: few random shapes picture; chaos pictures (also unrecognisable). no: clean render of the same ColorSVG, simple-but-real ColorSVG icons (<=4 paths), speckle-on-real-drawing images.
 `bezier` kind is held out of train/val (test only). Cross pairs keep the speckle/chaos rubrics from firing on few-shape pictures."""
import random, re
from pathlib import Path
import pandas as pd
from svg_drawer.judge.noise import NEG_STATEMENTS, few_random
from svg_drawer.common.seeds.render import Renderer

ST = NEG_STATEMENTS["unrecognisable"]
PARA = [ST, "The picture shows no identifiable object, creature, person or scene: just a handful of arbitrary coloured shapes.",
        "Nothing in this image looks like something known; it is a few random blobs or polygons placed arbitrarily."]
TRAIN_KINDS = ("poly", "mixed")

def main():
    out = Path("data/p3/v7"); img = Path("data/p3/v7_few"); img.mkdir(parents=True, exist_ok=True); out.mkdir(exist_ok=True)
    a = pd.read_parquet("data/sft_cs/all50k_clean.parquet").drop_duplicates("svg"); a = a[a.svg_tokens.astype(int) < 8000]
    src = a.sample(6000, random_state=0).reset_index(drop=True); src["split"] = ["train"] * 5200 + ["val"] * 400 + ["test"] * 400   # same split as v5/v6
    rest = a[~a.seed_id.isin(set(src.seed_id))]; rest = rest[rest.svg.map(lambda s: s.count("<path") <= 4)].sample(3100, random_state=0).reset_index(drop=True)
    rest["split"] = ["train"] * 2500 + ["val"] * 300 + ["test"] * 300
    rng = random.Random(21); rows, jobs = [], []
    def R(sid, sp, path, lab, st, mut, vt="V13", pid=None):
        return dict(seed_id=sid, split=sp, image_path=str(path), image_kind="few_shapes", statement=st, label=lab, variation_type=vt, category="noise", source_trace_id=None, mutation=mut, pair_id=pid or f"few-{Path(path).stem}", image_seed_id=sid)
    for r in src.itertuples():
        kind = rng.choice(TRAIN_KINDS if r.split != "test" else TRAIN_KINDS + ("bezier",))
        s, m = few_random(rng, kind); name = f"{r.seed_id}_f"; jobs.append((img / f"{name}.png", s)); st = rng.choice(PARA) if r.split == "train" else ST
        rows.append(R(r.seed_id, r.split, img / f"{name}.png", True, st, f"{m['kind']}:{m['layout']}:{m['n']}"))
        rows.append(R(r.seed_id, r.split, f"data/p3/v5_noise/{r.seed_id}_c.png", False, st, "clean", pid=f"few-{r.seed_id}_c"))
    for r in rest.itertuples():                       # simple but real icons -> hard negatives
        name = f"{r.seed_id}_s"; jobs.append((img / f"{name}.png", r.svg)); rows.append(R(r.seed_id, r.split, img / f"{name}.png", False, rng.choice(PARA) if r.split == "train" else ST, "simple_real", vt="V13s"))
    rend = Renderer(8, 384, "#ffffff", 4.0)
    for k in range(0, len(jobs), 400):
        ch = jobs[k:k + 400]; pngs = rend.render_many([s for _, s in ch])
        for (p, _), png in zip(ch, pngs):
            if png: p.write_bytes(png)
    rend.close()
    new = pd.DataFrame(rows); new = new[new.image_path.map(lambda p: Path(p).exists())]
    v6 = pd.read_parquet("data/p3/v6/pairs_balanced.parquet")
    chaos = v6[(v6.variation_type == "V11") & v6.label]; spk = v6[(v6.variation_type == "V10") & v6.label & ~v6.mutation.fillna("").str.startswith("blank")]
    ex = []
    c_tr = chaos[chaos.split == "train"].sample(1500, random_state=0); ex.append(c_tr.assign(statement=[rng.choice(PARA) for _ in range(len(c_tr))], label=True, variation_type="V14", pair_id=lambda x: "u-" + x.pair_id))
    ex.append(chaos[chaos.split == "test"].assign(statement=ST, label=True, variation_type="V14", pair_id=lambda x: "u-" + x.pair_id))                 # eval only
    s_tr = spk[spk.split == "train"].sample(1500, random_state=0); ex.append(s_tr.assign(statement=[rng.choice(PARA) for _ in range(len(s_tr))], label=False, variation_type="V14", pair_id=lambda x: "u-" + x.pair_id))
    f_tr = new[(new.variation_type == "V13") & new.label & (new.split == "train")].sample(1000, random_state=0)
    sp_st, ch_st = v6[v6.variation_type == "V10"].statement.unique().tolist(), v6[v6.variation_type == "V11"].statement.unique().tolist()
    ex.append(f_tr.assign(statement=[rng.choice(sp_st + ch_st) for _ in range(len(f_tr))], label=False, variation_type="V15", pair_id=lambda x: "n-" + x.pair_id))   # few-shape picture asked speckle/chaos -> no
    rb = pd.concat([v6, new] + ex, ignore_index=True).sample(frac=1, random_state=0).reset_index(drop=True)
    rb.to_parquet(out / "pairs_balanced.parquet", index=False); rb.to_parquet(out / "pairs.parquet", index=False)
    print(len(new), "new few-shape pairs;", len(rb), "total"); print(rb.groupby(["split", "variation_type"]).size().unstack(0))

if __name__ == "__main__":
    main()
