"""Convert the paper's public RULER dataset (HF hangyuran/RULER, 19,531 icon + 11,206 illustration prompt/rubric pairs) into our jsonl format.
Downloads the two parquet files (about 103 MB) into data/ruler_paper/ if missing. Writes data/ruler/paper_train.jsonl and paper_eval.jsonl
(eval = the last --n-eval rows of each file, train = the rest; ids are the paper's). Fields: id, source, instruction, user_prompt, items[title,description,guide].
usage: ruler_import_paper.py [--n-eval 100]"""
import argparse, json
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download
ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n-eval", type=int, default=100); a = ap.parse_args()
    out = ROOT / "data/ruler"; out.mkdir(parents=True, exist_ok=True); tr, ev = [], []
    for src, f in (("icon", "RULER_Icon_19k.parquet"), ("illustration", "RULER_Illustration_11k.parquet")):
        d = pd.read_parquet(hf_hub_download("hangyuran/RULER", f, repo_type="dataset", local_dir=ROOT / "data/ruler_paper"))
        rows = []
        for p, e in zip(d.prompt, d.extra_info):
            it = [{"title": x["title"], "description": x["description"], "guide": x["scoring_guide"], "weight": float(x["weight"])} for x in e["rubric_items"]]
            assert len(it) == 6 and [x["weight"] for x in it] == [5, 5, 5, 4, 5, 5], (e["id"], [x["weight"] for x in it])
            rows.append({"id": e["id"], "source": src, "instruction": e["prompt_text"], "user_prompt": p[0]["content"], "items": it})
        tr += rows[:-a.n_eval]; ev += rows[-a.n_eval:]
    for name, rs in (("paper_train", tr), ("paper_eval", ev)):
        with (out / f"{name}.jsonl").open("w") as fh:
            for r in rs: fh.write(json.dumps(r) + "\n")
        print(name, len(rs))
