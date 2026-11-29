"""V4 mismatch: statements from *other* seeds. Hard negatives = same domain/style tags, nearest description by embedding."""
from __future__ import annotations

import numpy as np


def embed(texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> np.ndarray:
    """CPU sentence embeddings; falls back to hashed bag-of-words if sentence-transformers is not installed."""
    try:
        from sentence_transformers import SentenceTransformer

        m = SentenceTransformer(model_name, device="cpu")
        return np.asarray(m.encode(texts, normalize_embeddings=True))
    except Exception:
        import re

        dim = 512
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                out[i, hash(w) % dim] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9)


def nearest_other_seeds(df, k: int = 5, hard_fraction: float = 0.7, seed: int = 0) -> dict[str, list[str]]:
    """For each seed_id, a list of other seed_ids to borrow statements from (split-local so splits never leak)."""
    rng = np.random.default_rng(seed)
    out: dict[str, list[str]] = {}
    for _, g in df.groupby("split"):
        ids = g.seed_id.tolist()
        if len(ids) < 2:
            continue
        E = embed(g.description.tolist())
        S = E @ E.T
        np.fill_diagonal(S, -np.inf)
        domain = g.tags.map(lambda t: t["domain"]).to_numpy()
        style = g.tags.map(lambda t: t["style"]).to_numpy()
        for i, sid in enumerate(ids):
            same = (domain == domain[i]) | (style == style[i])
            same[i] = False
            score = np.where(same, S[i], -np.inf)
            hard = [ids[j] for j in np.argsort(-score)[:k] if np.isfinite(score[j])]
            n_hard = int(round(k * hard_fraction))
            picks = hard[:n_hard]
            pool = [j for j in range(len(ids)) if j != i and ids[j] not in picks]
            picks += [ids[j] for j in rng.choice(pool, size=min(k - len(picks), len(pool)), replace=False)]
            out[sid] = picks
    return out
