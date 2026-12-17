"""Stage s5: logistic stacking of image-model probabilities with clinical / reading features.

Dev predictions of every stacker are produced out-of-fold with the same patient-level folds
used to train the image models (so dev AUCs and dev-chosen thresholds are honest); the test
prediction comes from a stacker refit on all dev exams.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .findings import basic_matrix, indicator_matrix, vocabulary
from .metrics import exam_level
from .train import prob_columns

def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def model_features(exams: pd.DataFrame, preds: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
                   n_classes: int) -> pd.DataFrame:
    """One column per model (binary: logit; multiclass: log-prob per class), dev=OOF, test=fold-mean."""
    cols = prob_columns(n_classes)
    feats = exams[["breast_exam_id"]].copy()
    for name, (oof, test) in preds.items():
        ex = exam_level(pd.concat([oof, test]), cols)
        ex = ex.set_index("breast_exam_id").reindex(exams.breast_exam_id)
        if n_classes == 1:
            feats[f"m_{name}"] = _logit(ex["prob"].values)
        else:
            for c in cols:
                feats[f"m_{name}_{c}"] = np.log(np.clip(ex[c].values, 1e-6, 1))
    return feats.reset_index(drop=True)


def oof_and_test(build_X, exams: pd.DataFrame, n_classes: int) -> np.ndarray:
    """Out-of-fold stacker predictions on dev (by the image-model folds) and refit-on-dev for test.

    `build_X(train_mask) -> array` builds the feature matrix for all exams, choosing anything
    data-dependent (the findings vocabulary) on the training rows only."""
    y = exams.label.values.astype(int)
    dev = (exams.split == "dev").values
    folds = exams.fold.values
    out = np.zeros((len(exams),) if n_classes == 1 else (len(exams), n_classes))

    def fit_predict(tr, te):
        X = np.nan_to_num(np.asarray(build_X(tr), float))
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        clf.fit(X[tr], y[tr])
        P = clf.predict_proba(X[te])
        if n_classes == 1:
            return P[:, list(clf.classes_).index(1)]
        full = np.zeros((te.sum(), n_classes))
        full[:, clf.classes_] = P
        return full

    for f in np.unique(folds[dev]):
        tr, te = dev & (folds != f), dev & (folds == f)
        out[te] = fit_predict(tr, te)
    out[~dev] = fit_predict(dev, ~dev)
    return out


def stack(exams: pd.DataFrame, preds: dict, n_classes: int, inputs: str, models: list[str] | None = None,
          findings: pd.DataFrame | None = None, cfg: dict | None = None):
    """inputs in {'images', 'clinical', 'reading', 'metadata_only'}; returns exam-level predictions.

    clinical = age (centred 60, /12, missing -> 60) + binary exam type, as in the manuscript;
    reading  = clinical + radiologist findings indicators (fold-local vocabulary, BI-RADS 0-5 only)."""
    exams = exams.reset_index(drop=True)
    img = None
    if inputs != "metadata_only":
        mf = model_features(exams, {k: v for k, v in preds.items() if models is None or k in models}, n_classes)
        img = mf.drop(columns="breast_exam_id").values

    def build_X(tr):
        parts = [] if img is None else [img]
        if inputs in ("clinical", "reading"):
            parts.append(basic_matrix(exams, cfg))
        if inputs == "reading":
            vocab = vocabulary(findings, exams.breast_exam_id[tr], "full", cfg["findings"]["min_count"])
            parts.append(indicator_matrix(findings, exams.breast_exam_id, vocab))
        if inputs == "metadata_only":
            parts.append((exams.exam_type.values == "screening").astype(float)[:, None])
        return np.column_stack(parts)

    P = oof_and_test(build_X, exams, n_classes)
    res = exams[["breast_exam_id", "patient", "label", "split", "fold"]].copy()
    if n_classes == 1:
        res["prob"] = P
    else:
        for c in range(n_classes):
            res[f"p{c}"] = P[:, c]
    return res
