"""pHash near-duplicate clustering + cluster-grouped train/val/test split."""
from __future__ import annotations

import io

import imagehash
import numpy as np
from PIL import Image


def phash_int(png: bytes) -> int:
    return int(str(imagehash.phash(Image.open(io.BytesIO(png)).convert("L"))), 16)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def cluster_hashes(hashes: list[int], max_hamming: int = 4) -> list[int]:
    """Greedy single-linkage-ish clustering via union-find. O(n^2) on 64-bit ints; fine for <=100k."""
    n = len(hashes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    arr = np.array(hashes, dtype=np.uint64)
    for i in range(n):
        x = arr[i] ^ arr[i + 1:]
        # popcount of uint64 vector
        d = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        for j in np.nonzero(d <= max_hamming)[0]:
            ri, rj = find(i), find(i + 1 + int(j))
            if ri != rj:
                parent[rj] = ri
    return [find(i) for i in range(n)]


def split_by_cluster(cluster_ids: list[int], fractions=(0.8, 0.1, 0.1), seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed)
    uniq = sorted(set(cluster_ids))
    rng.shuffle(uniq)
    cuts = np.cumsum(fractions)
    assign = {}
    for i, c in enumerate(uniq):
        f = (i + 0.5) / len(uniq)
        assign[c] = "train" if f < cuts[0] else ("val" if f < cuts[1] else "test")
    return [assign[c] for c in cluster_ids]
