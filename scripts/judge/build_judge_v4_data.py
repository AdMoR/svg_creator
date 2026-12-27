"""Judge data v4 = v3 sources + V9 synthetic scenes (exact labels for count/position/relation/colour/background) -> data/p3/v4."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, "scripts")
from probes import gen
from svg_drawer.common.config import load_config
from svg_drawer.judge.data.build import rebalance

def main():
    d = Path(load_config()["data_dir"]) / "p3"
    syn = gen(n_scenes=1500, seed=101, outdir="data/p3/synthetic_scenes", save=False)
    sc = sorted(syn.scene.unique()); val_sc = set(sc[:150])
    syn = syn.assign(seed_id=lambda x: "scene" + x.scene.astype(str), split=lambda x: x.scene.map(lambda s: "val" if s in val_sc else "train"),
                     image_kind="synthetic_scene", variation_type="V9", source_trace_id=None, mutation=None).drop(columns=["scene", "n_shapes"])
    syn["pair_id"] = [f"syn-{i:06d}" for i in range(len(syn))]
    base = pd.read_parquet(d / "v3" / "pairs.parquet")
    df = pd.concat([base, syn], ignore_index=True)
    MIX = {"V0": .17, "V1": .06, "V2": .09, "V3": .09, "V4": .06, "V5": .07, "V6": .07, "V6b": .14, "V7": .07, "V8": .07, "V9": .11}
    out = d / "v4"; out.mkdir(exist_ok=True)
    df.to_parquet(out / "pairs.parquet", index=False)
    rb = rebalance(df, MIX); rb.to_parquet(out / "pairs_balanced.parquet", index=False)
    print(len(rb), "label rate", rb.label.mean().round(3)); print(rb.groupby(["split", "variation_type"]).size().unstack(0))
    print(rb[rb.variation_type == "V9"].groupby(["category", "label"]).size().unstack())


if __name__ == "__main__":
    main()
