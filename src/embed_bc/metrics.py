"""Exam-level metrics, operating thresholds and patient-level bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)


def exam_level(df: pd.DataFrame, prob_cols: list[str]) -> pd.DataFrame:
    """Average image-level probabilities to the breast-exam level (how a radiologist reads a case)."""
    agg = {c: "mean" for c in prob_cols}
    agg.update({"label": "first", "patient": "first"})
    return df.groupby("breast_exam_id", sort=False).agg(agg).reset_index()


def safe_auc(y, p) -> float:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def macro_auc(y, P, classes=None) -> float:
    y = np.asarray(y)
    classes = range(P.shape[1]) if classes is None else classes
    aucs = [safe_auc((y == c).astype(int), P[:, c]) for c in classes if 0 < (y == c).sum() < len(y)]
    return float(np.mean(aucs)) if aucs else float("nan")


def task_metric(ex: pd.DataFrame, n_classes: int) -> float:
    if n_classes == 1:
        return safe_auc(ex.label, ex.prob)
    P = ex[[f"p{c}" for c in range(n_classes)]].values
    return macro_auc(ex.label.values, P)


# ----------------------------------------------------------------------------- binary
def binary_at(y, p, thr: float) -> dict:
    y, pred = np.asarray(y).astype(int), (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    div = lambda a, b: a / b if b else float("nan")  # noqa: E731
    return {"threshold": float(thr), "accuracy": div(tp + tn, len(y)), "sensitivity": div(tp, tp + fn),
            "specificity": div(tn, tn + fp), "ppv": div(tp, tp + fp), "npv": div(tn, tn + fn),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def choose_thresholds(y, p, sens_target: float = 0.9) -> dict:
    """Operating points chosen on dev, then frozen before touching test."""
    y, p = np.asarray(y), np.asarray(p)
    fpr, tpr, thr = roc_curve(y, p)
    thr = np.clip(thr, 0, 1)
    youden = float(thr[np.argmax(tpr - fpr)])
    cands = np.unique(p)
    accs = [((p >= t).astype(int) == y).mean() for t in cands]
    max_acc = float(cands[int(np.argmax(accs))])
    ok = np.where(tpr >= sens_target)[0]
    sens = float(thr[ok[0]]) if len(ok) else 0.0
    return {"default": 0.5, "youden": youden, "max_accuracy": max_acc, f"sens_{sens_target:.2f}": sens}


def ece(y, p, n_bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(n_bins) if (idx == b).any()))


def confidence_coverage(y, p, conf: float = 0.9) -> dict:
    """Keep only exams where max(p, 1-p) >= conf, i.e. |p - 0.5| >= conf - 0.5."""
    y, p = np.asarray(y).astype(int), np.asarray(p)
    keep = np.abs(p - 0.5) >= conf - 0.5
    pred = (p >= 0.5).astype(int)
    benign = keep & (pred == 0)
    return {"coverage": float(keep.mean()), "n": int(keep.sum()),
            "overall_correct": float((pred[keep] == y[keep]).mean()) if keep.any() else float("nan"),
            "benign_calls": int(benign.sum()), "benign_correct": int((y[benign] == 0).sum()),
            "cancers_missed_as_benign": int((y[benign] == 1).sum())}


# ------------------------------------------------------------------------- multiclass
def multiclass_metrics(y, P, classes) -> dict:
    y = np.asarray(y)
    pred = np.asarray(classes)[P.argmax(1)]
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=classes, average=None, zero_division=0)
    return {"accuracy": float((pred == y).mean()), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_auc": macro_auc(y, P), "confusion_matrix": confusion_matrix(y, pred, labels=classes).tolist(),
            "per_class": {int(c): {"precision": float(a), "recall": float(b), "f1": float(d), "support": int(s)}
                          for c, a, b, d, s in zip(classes, prec, rec, f1, sup)}}


# -------------------------------------------------------------------------- bootstrap
def patient_bootstrap(df: pd.DataFrame, fn, n: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Resample patients with replacement (all exams of a patient move together).

    `fn(df) -> dict[str, float]`. Returns {metric: (point, lo, hi)}.
    """
    rng = np.random.default_rng(seed)
    point = fn(df)
    groups = {p: idx for p, idx in df.groupby("patient").indices.items()}
    pats = np.array(list(groups))
    samples = {k: [] for k in point}
    for _ in range(n):
        pick = rng.choice(pats, size=len(pats), replace=True)
        idx = np.concatenate([groups[p] for p in pick])
        res = fn(df.iloc[idx])
        for k in point:
            samples[k].append(res[k])
    out = {}
    for k, v in point.items():
        arr = np.asarray(samples[k], float)
        arr = arr[np.isfinite(arr)]
        lo, hi = (np.quantile(arr, [alpha / 2, 1 - alpha / 2]) if len(arr) else (np.nan, np.nan))
        out[k] = (float(v), float(lo), float(hi))
    return out


def paired_bootstrap_diff(df: pd.DataFrame, col_a: str, col_b: str, n: int = 2000, seed: int = 0,
                          metric=None) -> dict:
    """metric(col_b) - metric(col_a) with a patient-level paired bootstrap CI and two-sided p-value.

    `metric(df, col) -> float`, default AUC of a binary probability column.
    """
    metric = metric or (lambda d, c: safe_auc(d.label, d[c]))
    rng = np.random.default_rng(seed)
    groups = df.groupby("patient").indices
    pats = np.array(list(groups))
    delta = metric(df, col_b) - metric(df, col_a)
    diffs = []
    for _ in range(n):
        idx = np.concatenate([groups[p] for p in rng.choice(pats, len(pats))])
        d = df.iloc[idx]
        diffs.append(metric(d, col_b) - metric(d, col_a))
    diffs = np.asarray(diffs, float)
    diffs = diffs[np.isfinite(diffs)]
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    p = float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    return {"delta": float(delta), "ci": [float(lo), float(hi)], "p_value": p, "n_exams": len(df)}
