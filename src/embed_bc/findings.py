"""Structured-findings features with fold-local vocabularies (Task A manuscript v2).

Predictors
    basic : age centred at 60 years / 12 (missing age -> 60) and binary exam type (screening vs diagnostic)
    full  : basic + indicators for every findings category (mass shape / margin / density, calcification
            finding / distribution, other findings, BI-RADS 0-5) seen in >= min_count breast exams of the
            training fold. Categories absent from the training vocabulary give all-zero indicators.
    birads / descriptors : exploratory comparators (basic + BI-RADS only, basic + descriptors only)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

FEATURE_SETS = ("basic", "full", "birads", "descriptors")


def basic_matrix(exams: pd.DataFrame, cfg: dict) -> np.ndarray:
    fb = cfg["findings_baseline"]
    age = pd.to_numeric(exams["age"], errors="coerce").fillna(fb["age_center"]).values
    age_c = (age - fb["age_center"]) / fb["age_scale"]
    screening = (exams["exam_type"].values == "screening").astype(float)
    return np.column_stack([age_c, screening])


def _token_filter(kind: str):
    if kind == "full":
        return lambda t: True
    if kind == "birads":
        return lambda t: t.startswith("birads=")
    if kind == "descriptors":
        return lambda t: not t.startswith("birads=")
    return lambda t: False


def vocabulary(findings: pd.DataFrame, train_ids, kind: str, min_count: int) -> list[str]:
    """Categories present in >= min_count *training* breast exams (labels are never used)."""
    if kind == "basic":
        return []
    f = findings[findings.breast_exam_id.isin(set(train_ids))]
    counts = f.drop_duplicates().groupby("token").breast_exam_id.nunique()
    keep = _token_filter(kind)
    return sorted(t for t, n in counts.items() if n >= min_count and keep(t))


def indicator_matrix(findings: pd.DataFrame, ids, vocab: list[str]) -> np.ndarray:
    ids = list(ids)
    X = np.zeros((len(ids), len(vocab)))
    if not vocab:
        return X
    col = {t: j for j, t in enumerate(vocab)}
    row = {b: i for i, b in enumerate(ids)}
    f = findings[findings.token.isin(col) & findings.breast_exam_id.isin(row)]
    X[f.breast_exam_id.map(row).values, f.token.map(col).values] = 1.0
    return X


def design(exams: pd.DataFrame, findings: pd.DataFrame, cfg: dict, kind: str, train_mask) -> tuple[np.ndarray, list]:
    """Feature matrix for all `exams`, with the findings vocabulary chosen on exams[train_mask]."""
    vocab = vocabulary(findings, exams.breast_exam_id[train_mask], kind, cfg["findings"]["min_count"])
    X = np.column_stack([basic_matrix(exams, cfg), indicator_matrix(findings, exams.breast_exam_id, vocab)])
    return X, vocab


def _lr(cfg: dict) -> LogisticRegression:
    fb = cfg["findings_baseline"]
    return LogisticRegression(C=fb["C"], max_iter=fb["max_iter"])


def oof_scores(exams: pd.DataFrame, findings: pd.DataFrame, cfg: dict, kind: str,
               label_col: str = "label", flip_heldout: bool = False) -> tuple[np.ndarray, dict]:
    """Out-of-fold probabilities over the patient-level folds in exams.fold (dev exams only)."""
    exams = exams.reset_index(drop=True)
    y = exams[label_col].values.astype(int)
    out = np.full(len(exams), np.nan)
    info = {"vocab_size": {}, "no_indicator_exams": 0}
    for f in sorted(exams.fold.unique()):
        te = (exams.fold == f).values
        tr = ~te
        assert not set(exams.patient[te]) & set(exams.patient[tr]), "patient leakage between folds"
        X, vocab = design(exams, findings, cfg, kind, tr)
        y_fit = y.copy()
        if flip_heldout:
            y_fit[te] = 1 - y_fit[te]  # held-out labels must have no influence
        clf = _lr(cfg).fit(X[tr], y_fit[tr])
        out[te] = clf.predict_proba(X[te])[:, 1]
        info["vocab_size"][int(f)] = len(vocab)
        if vocab:
            info["no_indicator_exams"] += int((X[te][:, 2:].sum(1) == 0).sum())
    return out, info
