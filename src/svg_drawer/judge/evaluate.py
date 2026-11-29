"""Judge evaluation: balanced accuracy, tau tuning with FPR constraint, slices. Logged to MLflow."""
from __future__ import annotations

import numpy as np
import pandas as pd

CONTROL_TYPES = ("V2", "V3", "V4")


def balanced_acc(y: np.ndarray, pred: np.ndarray) -> float:
    tpr = pred[y].mean() if y.any() else 0.0
    tnr = (~pred[~y]).mean() if (~y).any() else 0.0
    return float((tpr + tnr) / 2)


def tune_tau(df: pd.DataFrame, p: np.ndarray, max_fpr: float = 0.10) -> float:
    """Maximise balanced accuracy subject to FPR <= max_fpr on control types (V2+V3+V4)."""
    y = df.label.to_numpy(bool)
    ctrl = df.variation_type.isin(CONTROL_TYPES).to_numpy() & ~y
    best, best_t = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        pred = p > t
        fpr = pred[ctrl].mean() if ctrl.any() else 0.0
        if fpr <= max_fpr:
            ba = balanced_acc(y, pred)
            if ba > best:
                best, best_t = ba, float(t)
    return best_t


def report(df: pd.DataFrame, p: np.ndarray, tau: float) -> dict:
    y, pred = df.label.to_numpy(bool), p > tau
    ctrl = df.variation_type.isin(CONTROL_TYPES).to_numpy() & ~y
    m = {"balanced_acc": balanced_acc(y, pred), "fpr_controls": float(pred[ctrl].mean()) if ctrl.any() else float("nan"), "tau": tau}
    for col in ("variation_type", "category"):
        for k, g in df.assign(_pred=pred).groupby(col):
            m[f"acc/{col}/{k}"] = float((g._pred == g.label).mean())
    return m


def evaluate_judge(judge, df: pd.DataFrame, tau: float | None = None, max_fpr: float = 0.10) -> dict:
    pngs = [open(p, "rb").read() for p in df.image_path]
    p = np.asarray(judge.p_yes(pngs, df.statement.tolist()))
    tau = tau if tau is not None else tune_tau(df, p, max_fpr)
    return report(df, p, tau)
