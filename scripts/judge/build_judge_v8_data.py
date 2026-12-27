"""Judge data v8 = v7 + tier pairs from the Haiku-graded set (data/adaptive/grades.parquet).
Statements per image with subject X: T1 'This resembles X.' (tier>=1), T2 '... looks precisely like how X would typically be depicted.' (tier>=2), T3 '... X with many fine details.' (tier>=3).
Split: 4 subjects held out entirely (test) + ~12% of the remaining images to val and ~12% to test; images of one icon never cross splits."""
import random
from pathlib import Path
import pandas as pd

TIERS = ["This resembles {x}.", "This looks precisely like how {x} would typically be depicted.", "This looks like {x} with many fine details."]
PARA = [["This looks like {x}.", "The image resembles {x}, at least roughly."],
        ["This is a faithful, typical depiction of {x}.", "This depicts {x} the way it is usually drawn."],
        ["This is {x} drawn with many fine details.", "This depicts {x} with rich, refined details."]]
HELD = ["bell", "sneaker", "snowman", "jar"]
art = lambda s: ("an " if s[0] in "aeiou" else "a ") + s

def main():
    out = Path("data/p3/v8"); out.mkdir(exist_ok=True); G = pd.read_parquet("data/adaptive/grades.parquet").reset_index()
    rng = random.Random(3); u = G.sample(frac=1, random_state=0).reset_index(drop=True); sp = []
    for r in u.itertuples():
        x = rng.random(); sp.append("test" if r.subject in HELD else ("val" if x < 0.12 else ("test" if x < 0.24 else "train")))
    G = u.assign(split=sp); rows = []
    for r in G.itertuples():
        for k in range(3):
            st = (rng.choice([TIERS[k]] + PARA[k]) if r.split == "train" else TIERS[k]).format(x=art(r.subject))
            rows.append(dict(seed_id=r.id, split=r.split, image_path=f"data/adaptive/png/{r.id}.png", image_kind="tier_icon", statement=st, label=bool(r.tier >= k + 1), variation_type=f"V16_T{k+1}",
                             category="tier", source_trace_id=None, mutation=f"{r.subject}:{'deg-' + r.how if r.degraded else 'real'}:tier{r.tier}", pair_id=f"tier-{r.id}-{k+1}", image_seed_id=r.src_id))
    new = pd.DataFrame(rows); v7 = pd.read_parquet("data/p3/v7/pairs_balanced.parquet"); v7 = pd.concat([v7[v7.split == "train"].sample(frac=0.2, random_state=0), v7[v7.split != "train"]])   # replay 20% of v7 train rows (v8 continues from judge_v7)
    new_tr = pd.concat([new[new.split == "train"]] * 3)                               # small set: repeat training pairs x3 (different statement wordings are sampled per pair above)
    rb = pd.concat([v7, new_tr, new[new.split != "train"]], ignore_index=True).sample(frac=1, random_state=0).reset_index(drop=True)
    rb.to_parquet(out / "pairs_balanced.parquet", index=False); rb.to_parquet(out / "pairs.parquet", index=False); G.to_parquet(out / "tier_split.parquet")
    print(len(new), "tier pairs;", len(rb), "total"); print(new.groupby(["split", "variation_type"]).label.agg(["size", "mean"]).round(2).to_string())

if __name__ == "__main__":
    main()
