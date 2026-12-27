"""Stage 2: generate pairs of one kind for the natural samples. Every kind is a PairGenerator subclass (svg_drawer.dataset.pairs):

  hard_edit               smallest SVG edit the 27B rejects (needs --labeler 27b and the 27B server on :8098)
  noise                   heavily corrupted copy of the natural SVG (no labeler)
  wrong_subject_matched   natural SVG of another prompt with the same visual tags, different semantic category (no labeler, needs tags)
  policy                  27B-accepted vs 27B-rejected policy drawing (reads build_policy_pairs.py output; no labeler)

    PYTHONPATH=src .venv/bin/python scripts/dataset/2_pair_generation/generate_pairs.py --kind hard_edit --labeler 27b [--limit N] [--threads 4]
           [--split train] [--param key=value ...] [--list]
-> data/dataset/pairs/<kind>/pairs.jsonl, skipped.jsonl, png/, generator.json. Resumable.
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
import yaml  # noqa: E402
from svg_drawer.dataset.pairs import GENERATORS, LABELERS, GenContext, output_dir, run_generator  # noqa: E402
from svg_drawer.dataset.samples import TAGS_FILE, load_samples, read_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind"); ap.add_argument("--labeler", choices=sorted(LABELERS)); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--split", default=""); ap.add_argument("--param", nargs="*", default=[])
    ap.add_argument("--shuffle-seed", type=int, default=0, help="samples are processed in a fixed shuffled order (pilots = a random subset)")
    ap.add_argument("--out", default="", help="output folder name (default = kind)"); ap.add_argument("--list", action="store_true"); a = ap.parse_args()
    if a.list or not a.kind:
        for k, g in GENERATORS.items(): print(f"{k:24s} needs_labeler={g.needs_labeler}  {(g.__doc__ or sys.modules[g.__module__].__doc__ or '').strip().splitlines()[0]}")
        return
    gen = GENERATORS[a.kind](**{k: yaml.safe_load(v) for k, v in (p.split("=", 1) for p in a.param)})
    if gen.needs_labeler and not a.labeler: sys.exit(f"{a.kind} needs --labeler (27b, or ink for an offline dry run)")
    S = load_samples(); allS = {s.id: s for s in S}
    S = [s for s in S if not a.split or s.split == a.split]; random.Random(a.shuffle_seed).shuffle(S)
    if a.limit: S = S[:a.limit]
    ctx = GenContext(output_dir(a.out or a.kind), LABELERS[a.labeler]() if a.labeler else None, samples=allS, tags={r["id"]: r for r in read_jsonl(TAGS_FILE)})
    stats = run_generator(gen, S, ctx, threads=a.threads if gen.needs_labeler else 1)
    (ctx.out / "last_run.json").write_text(json.dumps({"args": vars(a), "stats": stats}, indent=1))


if __name__ == "__main__":
    main()
