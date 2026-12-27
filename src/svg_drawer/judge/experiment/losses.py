"""Loss terms. Each is selected in the config by its `name` with a `weight` and its own parameters; weight 0 disables it.
z = judge logits of a series in ascending level order, p = sigmoid(z) = P(yes).

Floor: listwise_rank and level_pair_rank subtract (subtract_floor=True) the loss of a judge whose P(yes) equals the level targets exactly, so 0 means
"orders as well as the target ladder", below 0 "separates the levels more than the targets". The subtraction is a constant: gradients are unchanged.

name                    what it asks                                                                        old name (listwise5/7)
listwise_rank           strict order of the ladder (all levels but the hard negative), ListMLE              rank / list
level_pair_rank         pairwise order between level groups only: wrong subject < noise < primitive < parts < finished;
                        ties inside a group (no pair). Hard negative excluded                              (new)
style_matched_contrast  a policy drawing 27B accepted scores above the one it rejected, same prompt        (new)
pair_contrast:<kind>    positive above negative for an extra pair kind (hard_edit, noise, wrong_subject_matched, ...)   (new)
hard_negative_rank    every positive level scores above the hard negative (pairwise softplus)               part of rank (w_hard)
calibration           P(yes) inside a band around the level target; negatives only capped                   cal
positive_floor        finished drawing reaches P(yes) >= min_score                                          nat
negative_margin       finished drawing beats wrong-subject (-4) and hard negative (-5) by >= margin          margin
score_range           the series spans >= min_range of the P(yes) range                                     range
adjacent_level_gap    consecutive positive levels differ by >= gap                                          adj
wrong_instruction     finished drawing scored under another task's instruction stays <= cap (extra pass)    mism
color_invariance      hue-shifted finished drawing keeps its P(yes) (extra pass)                            recol
"""
from __future__ import annotations

import io
import math

import numpy as np
import torch
import torch.nn.functional as F

from .base import Context, LossTerm, Scored


def _bce_minus_entropy(z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """BCE(sigmoid(z), t) - H(t): 0 when P(yes) == t."""
    return F.binary_cross_entropy_with_logits(z, t, reduction="none") - F.binary_cross_entropy(t, t, reduction="none")


def target_logits(x: Scored, ctx: Context) -> torch.Tensor:
    """Logits of a judge that hits the level targets exactly."""
    top = x.series.top; p = [min(max(ctx.targets.target(l, top), 1e-4), 1 - 1e-4) for l in x.series.levels]
    return x.z.new_tensor([math.log(q / (1 - q)) for q in p])


class ListwiseRank(LossTerm):
    """ListMLE (Plackett-Luce) over the ladder, best level first. temperature < 1 sharpens; normalize=True divides by log(n!)/(n-1), the loss of a flat score."""
    name = "listwise_rank"

    def __init__(self, weight=1.0, temperature: float = 1.0, normalize: bool = False, subtract_floor: bool = True):
        super().__init__(weight); self.temperature = temperature; self.normalize = normalize; self.subtract_floor = subtract_floor

    def _listmle(self, z):
        o = z.flip(0) / self.temperature; n = len(o)
        v = sum(torch.logsumexp(o[i:], 0) - o[i] for i in range(n - 1)) / (n - 1)
        if self.normalize: v = v / (sum(np.log(n - i) for i in range(n - 1)) / (n - 1))
        return v

    def compute(self, x: Scored, ctx: Context):
        idx = x.series.ladder_idx
        if len(idx) < 2: return x.z.new_zeros(())
        v = self._listmle(x.z[idx])
        return v - self._listmle(target_logits(x, ctx)[idx]) if self.subtract_floor else v


class LevelPairRank(LossTerm):
    """Pairwise logistic loss softplus((z_low - z_high) / temperature), averaged over pairs of images in different level groups.
    Groups: wrong subject < noise < primitive < parts < finished. order_parts=True also orders the build-up parts among themselves (part k < part k+1);
    wrong_subject_below_noise=False puts wrong subject and noise in one group (tied). Pairs inside a group carry no loss. Hard negative excluded."""
    name = "level_pair_rank"

    def __init__(self, weight=1.0, temperature: float = 1.0, order_parts: bool = True, wrong_subject_below_noise: bool = True, subtract_floor: bool = True):
        super().__init__(weight); self.temperature = temperature; self.order_parts = order_parts; self.wsbn = wrong_subject_below_noise; self.subtract_floor = subtract_floor

    def group(self, level: int, top: int) -> int:
        if level <= -3: return 0
        if level < 0: return 1 if self.wsbn else 0
        if self.order_parts: return 2 + level
        return 2 if level == 0 else 4 if level == top else 3

    def _pairs(self, s):
        idx = s.ladder_idx; g = [self.group(s.levels[i], s.top) for i in idx]
        lo = [idx[a] for a in range(len(idx)) for b in range(len(idx)) if g[a] < g[b]]; hi = [idx[b] for a in range(len(idx)) for b in range(len(idx)) if g[a] < g[b]]
        return lo, hi

    def compute(self, x: Scored, ctx: Context):
        lo, hi = self._pairs(x.series)
        if not lo: return x.z.new_zeros(())
        f = lambda z: F.softplus((z[lo] - z[hi]) / self.temperature).mean()
        v = f(x.z)
        return v - f(target_logits(x, ctx)) if self.subtract_floor else v


class PairContrast(LossTerm):
    """Generic pair term for the pair kinds of 2_pair_generation: positive above negative, softplus((z_neg - z_pos) / temperature).
    Configured as `pair_contrast:<kind>` (e.g. pair_contrast:hard_edit); logged as pair_contrast_<kind>. Needs data.pair_kinds to include the kind.
    0 for series without a pair of that kind (training samples one pair per series; evaluation uses all)."""
    name = "pair_contrast"; extra_forward = True

    def __init__(self, weight=1.0, kind: str = "", temperature: float = 1.0):
        super().__init__(weight)
        if not kind: raise ValueError("pair_contrast needs a kind: write it as pair_contrast:<kind> in losses")
        self.kind = kind; self.name = f"pair_contrast_{kind}"; self.temperature = temperature

    def compute(self, x: Scored, ctx: Context):
        zp = x.z_pairs.get(self.kind)
        if zp is None: return x.z.new_zeros(())
        return F.softplus((zp[1] - zp[0]) / self.temperature).mean()


class StyleMatchedContrast(LossTerm):
    """Same prompt, same policy, same drawing style: each policy drawing 27B accepted (P >= .2) must score above the one it rejected (the hard negative,
    P < .2). softplus((z_rejected - z_accepted) / temperature). Removes the "policy style = bad" shortcut that dataset-only positives allow.
    0 for series without a policy pair (in training one accepted drawing is sampled per series; evaluation uses all)."""
    name = "style_matched_contrast"; uses_policy = True; extra_forward = True

    def __init__(self, weight=1.0, temperature: float = 1.0):
        super().__init__(weight); self.temperature = temperature

    def compute(self, x: Scored, ctx: Context):
        if x.z_policy is None or not len(x.z_policy) or not x.series.has_hard_negative: return x.z.new_zeros(())
        return F.softplus((x.z[0] - x.z_policy) / self.temperature).mean()


class HardNegativeRank(LossTerm):
    name = "hard_negative_rank"

    def compute(self, x: Scored, ctx: Context):
        s = x.series
        if not s.has_hard_negative: return x.z.new_zeros(())
        return F.softplus(x.z[0] - x.z[s.positive_idx]).mean()


class Calibration(LossTerm):
    """Pull P(yes) towards the level target only when it leaves the allowed region: negatives above `negative_cap`, positives outside target +- tolerance.
    include_finished=False leaves the finished drawing to positive_floor. The hard negative counts with hard_negative_weight."""
    name = "calibration"

    def __init__(self, weight=1.0, tolerance: float = .05, include_finished: bool = True, hard_negative_weight: float = .5):
        super().__init__(weight); self.tolerance = tolerance; self.include_finished = include_finished; self.hard_negative_weight = hard_negative_weight

    def compute(self, x: Scored, ctx: Context):
        s, p, T = x.series, x.p.detach(), ctx.targets; top = s.top; tgt = []
        for pi, l in zip(p, s.levels):
            if l < 0: tgt.append(torch.clamp(pi, max=T.negative_cap))
            else: t = T.target(l, top); tgt.append(torch.clamp(pi, t - self.tolerance, t + self.tolerance))
        ce = _bce_minus_entropy(x.z, torch.stack(tgt))
        idx = s.ladder_idx if self.include_finished else s.ladder_idx[:-1]
        v = ce[idx].mean() if idx else x.z.new_zeros(())
        if s.has_hard_negative: v = v + self.hard_negative_weight * ce[0]
        return v


class PositiveFloor(LossTerm):
    name = "positive_floor"

    def __init__(self, weight=1.0, min_score: float = .8):
        super().__init__(weight); self.min_score = min_score

    def compute(self, x: Scored, ctx: Context): return F.relu(self.min_score - x.p[-1]) ** 2


class NegativeMargin(LossTerm):
    name = "negative_margin"

    def __init__(self, weight=1.0, margin: float = .3):
        super().__init__(weight); self.margin = margin

    def compute(self, x: Scored, ctx: Context):
        ng = x.series.idx(-4, -5); p = x.p
        return (F.relu(self.margin - (p[-1] - p[ng])) ** 2).mean() if ng else x.z.new_zeros(())


class ScoreRange(LossTerm):
    name = "score_range"

    def __init__(self, weight=1.0, min_range: float = .7):
        super().__init__(weight); self.min_range = min_range

    def compute(self, x: Scored, ctx: Context): p = x.p; return F.relu(self.min_range - (p.max() - p.min())) ** 2


class AdjacentLevelGap(LossTerm):
    name = "adjacent_level_gap"

    def __init__(self, weight=1.0, gap: float = .03):
        super().__init__(weight); self.gap = gap

    def compute(self, x: Scored, ctx: Context):
        pos = x.series.positive_idx; p = x.p[pos]
        return F.relu(self.gap - (p[1:] - p[:-1])).mean() if len(pos) > 1 else x.z.new_zeros(())


class WrongInstruction(LossTerm):
    """Kills instruction-independent shortcuts ("a bold black shape is always good")."""
    name = "wrong_instruction"; extra_forward = True

    def __init__(self, weight=1.0, cap: float = .15):
        super().__init__(weight); self.cap = cap

    def compute(self, x: Scored, ctx: Context):
        other = ctx.rng.choice(ctx.pool)
        while other.pid == x.series.pid: other = ctx.rng.choice(ctx.pool)
        p = torch.sigmoid(ctx.judge.z(x.series.images[-1], other.rubric))
        return F.relu(p - self.cap) ** 2


def hue_shift(image, rng) -> io.BytesIO:
    from PIL import Image
    im = Image.open(image).convert("RGB").convert("HSV"); a = np.array(im); a[..., 0] = (a[..., 0].astype(int) + rng.randint(40, 215)) % 256
    if hasattr(image, "seek"): image.seek(0)
    b = io.BytesIO(); Image.fromarray(a, "HSV").convert("RGB").save(b, "PNG"); b.seek(0); return b


class ColorInvariance(LossTerm):
    name = "color_invariance"; extra_forward = True

    def compute(self, x: Scored, ctx: Context):
        pa = torch.sigmoid(ctx.judge.z(hue_shift(x.series.images[-1], ctx.rng), x.series.rubric))
        return (pa - x.p[-1].detach()) ** 2
