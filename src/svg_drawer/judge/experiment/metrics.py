"""Evaluation metrics. Series metrics run on val / test series, gate metrics on the policy-drawing gate (judge P(yes) vs Qwen 27B P(yes)).

name (logged as <split>/<name>[_<suffix>])   meaning                                                                    old name
pair_accuracy                                share of ladder pairs (i < j) with z_j > z_i; suffixes detail / noise / across / wrong_subject    all / detail / ...
fully_ordered                                share of series whose ladder is perfectly ordered                          full
hard_negative_accuracy                       share of (positive, hard negative) pairs ordered correctly                 hard
level_spearman                               mean per-series Spearman between level and score                           spearman
calibration_mae                              mean |P(yes) - level target| over ladder images                            cal_mae
score_range                                  mean P(yes) span of a series; suffix ok = share with span >= min_range     range_mean / range_ge_0.7
negative_margin_ok                           share of series where finished - max(wrong subject, hard negative) >= min_gap    margin_ok
mean_score                                   mean P(yes) by level kind: suffixes noise / wrong_subject / primitive / finished / hard_negative    p_noise / p_top / ...
policy_pair_accuracy                         share of (27B-accepted, 27B-rejected) policy drawings of one prompt ordered correctly   (new)
extra_pair_accuracy                          per extra pair kind (suffix = kind): positive above negative                    (new)
mean_score_policy_pair                       mean P(yes): suffixes accepted / rejected (27B-accepted policy drawings / hard negative)  (new)
spearman_vs_27b      (gate)                  Spearman between judge and 27B scores                                      gate spearman
auc_vs_27b           (gate)                  AUC of judge scores for "27B P(yes) >= threshold"                         auc_27b_ge_.1
false_accept_rate    (gate)                  share of drawings with judge P > .5 and 27B P < .1                         false_accept
mean_score_policy    (gate)                  mean judge P(yes)                                                          p_mean
"""
from __future__ import annotations

import numpy as np
import torch

from .base import GateMetric, Scored, SeriesMetric


def _np(x: Scored):
    s = x.series; z = x.z.detach().float().cpu().numpy(); return s, z, 1 / (1 + np.exp(-z))


class PairAccuracy(SeriesMetric):
    name = "pair_accuracy"

    def values(self, x):
        s, z, _ = _np(x); idx = s.ladder_idx; lv = [s.levels[i] for i in idx]; zz = z[idx]; out = {"": [], "detail": [], "noise": [], "across": [], "wrong_subject": []}
        for i in range(len(lv)):
            for j in range(i + 1, len(lv)):
                ok = float(zz[j] > zz[i]) + .5 * float(zz[j] == zz[i]); out[""].append(ok)
                out["wrong_subject" if lv[i] <= -3 else "detail" if lv[i] >= 0 else "noise" if lv[j] <= 0 else "across"].append(ok)
        return out


class FullyOrdered(SeriesMetric):
    name = "fully_ordered"

    def values(self, x):
        s, z, _ = _np(x); zz = z[s.ladder_idx]; return {"": [float(np.all(np.diff(zz) > 0))]}


class HardNegativeAccuracy(SeriesMetric):
    name = "hard_negative_accuracy"

    def values(self, x):
        s, z, _ = _np(x)
        return {"": [float(z[j] > z[0]) for j in s.positive_idx]} if s.has_hard_negative else {}


class LevelSpearman(SeriesMetric):
    name = "level_spearman"

    def values(self, x):
        s, z, _ = _np(x); zz = z[s.ladder_idx]
        return {"": [float(np.corrcoef(np.argsort(np.argsort(zz)), np.arange(len(zz)))[0, 1])]}


class CalibrationMAE(SeriesMetric):
    name = "calibration_mae"

    def values(self, x):
        s, _, p = _np(x); top = s.top
        return {"": [abs(p[i] - self.targets.target(s.levels[i], top)) for i in s.ladder_idx]}


class ScoreRangeMetric(SeriesMetric):
    name = "score_range"

    def values(self, x):
        s, _, p = _np(x); p = p[s.ladder_idx]; span = float(p.max() - p.min()); return {"": [span], "ok": [float(span >= self.params.get("min_range", .7))]}


class NegativeMarginOK(SeriesMetric):
    name = "negative_margin_ok"

    def values(self, x):
        s, _, p = _np(x); ng = s.idx(-4, -5)
        return {"": [float(p[-1] - p[ng].max() >= self.params.get("min_gap", .5))]} if ng else {}


class MeanScore(SeriesMetric):
    name = "mean_score"

    def values(self, x):
        s, _, p = _np(x); out = {"noise": [], "wrong_subject": [], "primitive": [], "finished": [float(p[-1])], "hard_negative": []}
        for i, l in enumerate(s.levels):
            if l == -5: out["hard_negative"].append(float(p[i]))
            elif l <= -3: out["wrong_subject"].append(float(p[i]))
            elif l < 0: out["noise"].append(float(p[i]))
            elif l == 0: out["primitive"].append(float(p[i]))
        return {k: v for k, v in out.items() if v}


class PolicyPairAccuracy(SeriesMetric):
    name = "policy_pair_accuracy"; uses_policy = True

    def values(self, x):
        if x.z_policy is None or not x.series.has_hard_negative: return {}
        z0 = float(x.z[0]); return {"": [float(v > z0) + .5 * float(v == z0) for v in x.z_policy.detach().float().cpu().numpy()]}


class MeanScorePolicyPair(SeriesMetric):
    name = "mean_score_policy_pair"; uses_policy = True

    def values(self, x):
        if x.z_policy is None or not x.series.has_hard_negative: return {}
        return {"accepted": [float(v) for v in torch.sigmoid(x.z_policy.detach().float()).cpu().numpy()], "rejected": [float(torch.sigmoid(x.z[0].detach().float()))]}


class ExtraPairAccuracy(SeriesMetric):
    """Per extra pair kind: share of pairs with z_positive > z_negative. Logged as <split>/extra_pair_accuracy_<kind>."""
    name = "extra_pair_accuracy"

    def values(self, x):
        return {k: [float(a > b) + .5 * float(a == b) for a, b in zip(zp[0].detach().float().cpu().numpy(), zp[1].detach().float().cpu().numpy())] for k, zp in x.z_pairs.items()}


# ------------------------------------------------------------------------------------------------------------------------------- gate
class SpearmanVs27B(GateMetric):
    name = "spearman_vs_27b"

    def value(self, p, q):
        from scipy.stats import spearmanr
        return float(spearmanr(p, q)[0])


class AUCVs27B(GateMetric):
    name = "auc_vs_27b"

    def value(self, p, q):
        from scipy.stats import rankdata
        y = q >= self.params.get("threshold", .1); npos, nneg = int(y.sum()), int((~y).sum())
        if npos < 3 or nneg < 3: return .5
        return float((rankdata(p)[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


class FalseAcceptRate(GateMetric):
    name = "false_accept_rate"

    def value(self, p, q): return float(np.mean((p > .5) & (q < .1)))


class MeanScorePolicy(GateMetric):
    name = "mean_score_policy"

    def value(self, p, q): return float(np.mean(p))


# --------------------------------------------------------------------------------------------------------------------- selection score
TRANSFORMS = {
    "identity": lambda v: v,
    "clip0": lambda v: max(0., v),                      # negative correlations count as 0
    "one_minus_5x": lambda v: max(0., 1 - 5 * v),       # false-accept rate -> [0, 1], 20% = 0
    "gini": lambda v: max(0., 2 * v - 1),               # AUC -> [0, 1]
}


def selection_score(values: dict[str, float], terms: list[dict]) -> tuple[float, dict[str, float]]:
    """terms: [{metric: 'val/pair_accuracy', transform: 'identity'}, ...] -> (mean, per-term values). Missing metrics count 0."""
    t = {d["metric"]: TRANSFORMS[d.get("transform", "identity")](values.get(d["metric"], 0.)) for d in terms}
    return float(np.mean(list(t.values()))) if t else 0., t
