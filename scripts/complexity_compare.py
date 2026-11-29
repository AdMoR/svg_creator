"""Complexity stats + duplicate check across SVG-Stack, instruct_svg, sentence_svg_10k -> data/analysis/complexity/."""
import glob, hashlib, io, re
from pathlib import Path
import pandas as pd

OUT = Path("data/analysis/complexity"); OUT.mkdir(parents=True, exist_ok=True)
SHAPE = re.compile(r"<(?:path|rect|circle|ellipse|polygon|polyline|line)\b")
GEOM = re.compile(r'\b(?:d|points|x|y|cx|cy|r|rx|ry|width|height|x1|y1|x2|y2)="([^"]*)"')
CMD = re.compile(r"[MmLlHhVvCcSsQqTtAa]")
COL = re.compile(r"#[0-9a-fA-F]{3,8}\b")

def h(s): return hashlib.md5(s.encode("utf8", "ignore")).hexdigest()[:16]

def stats(svgs, src):
    s = pd.Series(list(svgs), dtype=str)
    df = pd.DataFrame({"src": src, "chars": s.str.len(), "shapes": s.str.count(SHAPE),
        "path_cmds": s.str.extract(r"", expand=False) if False else s.apply(lambda x: sum(len(CMD.findall(d)) for d in re.findall(r'\bd="([^"]*)"', x))),
        "colors": s.apply(lambda x: len(set(COL.findall(x)))), "gradient": s.str.contains("Gradient"),
        "transform": s.str.contains("transform="), "has_text": s.str.contains("<text"), "has_image": s.str.contains("<image")})
    df["h_full"] = s.apply(lambda x: h(re.sub(r"\s+", "", x)))
    df["h_geom"] = s.apply(lambda x: h("|".join(GEOM.findall(x))) if GEOM.search(x) else None)
    return df

if __name__ == "__main__":
    parts = []
    for f in sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/datasets--starvector--svg-stack/snapshots/*/data/train-*.parquet"))):
        parts.append(stats(pd.read_parquet(f, columns=["Svg"]).Svg, "svg-stack")); print(f[-30:], len(parts[-1]), flush=True)
    parts.append(stats(pd.read_parquet(glob.glob("data/extra/instruct_svg/data/*.parquet")[0]).output, "instruct_svg"))
    parts.append(stats(pd.read_csv("data/extra/sentence_svg_10k/cleaned_sentences_with_scores_with_svgs.csv").svg_code.dropna(), "sentence_svg_10k"))
    df = pd.concat(parts, ignore_index=True); df.to_parquet(OUT / "stats.parquet")
    q = df.groupby("src")[["chars", "shapes", "path_cmds", "colors"]].describe(percentiles=[.25, .5, .75, .9]).T
    print(q.round(0).to_string())
    print(df.groupby("src")[["gradient", "transform", "has_text", "has_image"]].mean().round(3))
    for k in ["h_full", "h_geom"]:
        d = df.dropna(subset=[k]); print("\n==", k)
        print("within-source duplicate rate:", (1 - d.groupby("src")[k].nunique() / d.groupby("src")[k].size()).round(4).to_dict())
        stack = set(d[d.src == "svg-stack"][k])
        for s in ["instruct_svg", "sentence_svg_10k"]:
            x = d[d.src == s][k]; print(s, "in svg-stack:", x.isin(stack).sum(), "/", len(x))
        a, b = set(d[d.src == "instruct_svg"][k]), set(d[d.src == "sentence_svg_10k"][k]); print("instruct ∩ sentence:", len(a & b))
