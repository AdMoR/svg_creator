"""Prompt sets for the two GRPO stages (disjoint by seed_id, and disjoint from the SFT training seeds):
  A  coarse stage train: captions of ColorSVG icons NOT used in SFT (haiku_subagent pool) + extracted subject
  B  fine stage train:   data/hr dataset_neg split=train (annotated hierarchical rubrics)
  C  held-out eval:      C_fine = hr split=test (500, rubrics) ; C_coarse = 200 captions from the unused pool (not in A)
usage: rl_make_splits.py"""
import re, pandas as pd
a50 = pd.read_parquet("data/sft_cs/all50k.parquet"); b = pd.read_parquet("data/sft_cs/all90k.parquet"); hr = pd.read_parquet("data/hr/dataset_neg.parquet")
pool = b[~b.seed_id.isin(a50.seed_id) & ~b.seed_id.isin(hr.seed_id)][["seed_id", "description"]].reset_index(drop=True)
COL = set("white black grey gray red blue green yellow orange purple pink brown beige teal navy cyan magenta gold golden silver light dark pale bright small large big tiny little round square flat cartoon simple outlined colourful colorful striped".split())
STOP = r"(?:with|on|in|against|holding|wearing|and|beside|next|surrounded|inside|made|drawn|set|shown|featuring|that|having|over|at|of|from|under|above|for|resting|sitting|standing)"
def subject(c):
    c = c.strip().rstrip(".")
    m = re.search(r"\b(?:icon|illustration|drawing|emoji|symbol|sticker|logo|pictogram|badge)s? of (?:an?|the|two|three|four|five)?\s*(.+)", c, re.I)
    t = m.group(1) if m else re.sub(r"^(?:an?|the)\s+", "", c, flags=re.I)
    t = re.split(rf"\s+{STOP}\b|,|;", t)[0].strip()
    w = t.split()
    while len(w) > 1 and w[0].lower() in COL: w = w[1:]
    w = w[:4]
    while w and w[-1].lower() in ("a", "an", "the", "into", "to", "or", "its", "their"): w = w[:-1]
    return " ".join(w) if w and len(" ".join(w)) >= 3 else None
pool["subject"] = pool.description.map(subject)
pool = pool[pool.subject.notna() & (pool.description.str.len() < 220)].reset_index(drop=True)
C = pool.sample(200, random_state=0); A = pool.drop(C.index).sample(8000, random_state=1)
B = hr[hr.split == "train"][["seed_id", "instruction"]]; CF = hr[hr.split == "test"][["seed_id", "instruction"]]
for n, d in dict(A=A, B=B, C_coarse=C, C_fine=CF).items(): d.reset_index(drop=True).to_parquet(f"data/rl/{n}.parquet"); print(n, len(d))
ids = [set(x.seed_id) for x in (A, B, C, CF)]
assert all(not (ids[i] & ids[j]) for i in range(4) for j in range(i + 1, 4)), "overlap"
assert not (set(A.seed_id) | set(C.seed_id)) & set(a50.seed_id), "overlaps SFT seeds"
print("disjoint OK"); print(A.sample(10, random_state=0)[["subject", "description"]].to_string(max_colwidth=90))
