"""Figures logged to MLflow: per-series sheets (images + P(yes) vs target) and the calibration / score distribution plot."""
from __future__ import annotations

import numpy as np

from svg_drawer.dataset.mix.series import Series, TargetLadder, level_kind


def _label(level: int, top: int) -> str:
    k = level_kind(level, top)
    return {"hard_negative": "hard negative", "wrong_subject": f"L{level:+d} wrong subject", "noise": f"L{level:+d} noise", "primitive": "L0 primitive"}.get(k, f"L{level:+d}")


def log_series_sheets(tracker, tag: str, S: list[Series], Z: list[np.ndarray], targets: TargetLadder):
    if not tracker.enabled or not S: return
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from PIL import Image
    for s, z in zip(S, Z):
        p = 1 / (1 + np.exp(-np.asarray(z))); n = len(s.levels); top = s.top
        fig, ax = plt.subplots(2, n, figsize=(1.9 * n, 3.4), gridspec_kw={"height_ratios": [4, 1]}); ax = np.atleast_2d(ax).reshape(2, n)
        for i, l in enumerate(s.levels):
            im = Image.open(s.images[i]).convert("RGB"); im.thumbnail((300, 300)); ax[0, i].imshow(im); ax[0, i].axis("off"); ax[0, i].set_title(_label(l, top), fontsize=8)
            ax[1, i].bar([0], [p[i]], color="#2a6fdb", width=.5); ax[1, i].plot([-.4, .4], [targets.target(l, top)] * 2, color="#d9822b", lw=2)
            ax[1, i].set_ylim(0, 1); ax[1, i].set_xlim(-.5, .5); ax[1, i].set_xticks([]); ax[1, i].set_yticks([0, .5, 1] if i == 0 else []); ax[1, i].set_xlabel(f"P={p[i]:.2f}", fontsize=8)
        fig.suptitle(f"{s.split} {s.pid[:12]} ({s.dataset}) · blue = P(yes), orange = target", fontsize=9); fig.tight_layout()
        tracker.log_figure(fig, f"examples/{tag}/{s.split}_{s.pid[:12]}.png"); plt.close(fig)


def log_score_distribution(tracker, tag: str, S: list[Series], Z: list[np.ndarray], targets: TargetLadder):
    if not tracker.enabled or not S: return
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    p = np.concatenate([1 / (1 + np.exp(-np.asarray(z))) for z in Z]); t = np.concatenate([[targets.target(l, s.top) for l in s.levels] for s in S])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(t + np.random.default_rng(0).normal(0, .008, len(t)), p, s=6, alpha=.4); ax[0].plot([0, 1], [0, 1], color="#d9822b"); ax[0].set_xlabel("level target"); ax[0].set_ylabel("P(yes)"); ax[0].set_title("calibration (test)")
    ax[1].hist(p, bins=20, range=(0, 1), color="#2a6fdb"); ax[1].set_xlabel("P(yes)"); ax[1].set_title("score distribution (test)"); fig.tight_layout()
    tracker.log_figure(fig, f"examples/{tag}/calibration_distribution.png"); plt.close(fig)
