"""Stage 3: manifest of the dataset (one row per natural sample: tags + ladder / hard negative / policy pair / extra pair kinds) and a report of
the counts by dataset, colour, shape bin and semantic category. The training mix itself is configured in the experiment config (data.*) and
implemented in svg_drawer.dataset.mix.series.

    PYTHONPATH=src .venv/bin/python scripts/dataset/3_dataset_mix/build_manifest.py   -> data/dataset/manifest.jsonl, data/dataset/manifest_report.md
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "src"))
from svg_drawer.dataset.mix.manifest import MANIFEST, build_manifest, report  # noqa: E402
from svg_drawer.dataset.samples import DATASET_DIR  # noqa: E402

rows = build_manifest(); md = report(rows); (DATASET_DIR / "manifest_report.md").write_text(md + "\n")
print(md); print(f"\n-> {MANIFEST}, {DATASET_DIR / 'manifest_report.md'}")
