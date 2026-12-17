"""Task A structured-findings study (manuscript v2): does what the radiologist recorded add to age and
exam type for separating malignant from benign pathology?

Development exams only (the historical holdout is not used). Five patient-level folds; fold-local
findings vocabulary; regularised logistic regression (C=1, 2,000 iterations); pooled out-of-fold AUC,
average precision and Brier score; percentile 95% CIs from 2,000 patient-cluster bootstrap draws (seed 42)
shared by all models, so differences are paired. No operating threshold is selected.

Writes outputs/metrics/a_findings_baseline.json, findings_table1.csv, findings_table2.csv and
outputs/predictions/a_findings_oof.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .cohort import label_from_severities
from .findings import oof_scores
from .utils import out_dirs, write_json

MODELS = {
    "basic": "Age and examination type",
    "full": "Age, examination type, and full findings",
    "birads": "Age, examination type, and BI-RADS only",
    "descriptors": "Age, examination type, and descriptors without BI-RADS",
}
STRATA = {"needle": "Needle only", "needle+surgical": "Needle and surgical", "surgical": "Surgical only"}


def _draws(patients: np.ndarray, n: int, seed: int) -> list[np.ndarray]:
    """Bootstrap draws of patients (with replacement), shared by every model and contrast."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(patients)
    return [rng.choice(uniq, size=len(uniq), replace=True) for _ in range(n)]


def _index_draws(patients: np.ndarray, draws) -> list[np.ndarray]:
    groups = pd.Series(np.arange(len(patients))).groupby(patients).apply(np.array).to_dict()
    return [np.concatenate([groups[p] for p in d if p in groups]) for d in draws]


def _auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan


def bootstrap(y, scores: dict[str, np.ndarray], patients, cfg, contrasts) -> dict:
    """AUC CIs per model and paired AUC differences; one-class draws are omitted."""
    ev = cfg["eval"]
    idx = _index_draws(np.asarray(patients), _draws(np.asarray(patients), ev["n_bootstrap"], cfg["seed"]))
    aucs = {k: [] for k in scores}
    one_class = 0
    for ii in idx:
        yy = y[ii]
        if len(np.unique(yy)) < 2:
            one_class += 1
            continue
        for k, p in scores.items():
            aucs[k].append(roc_auc_score(yy, p[ii]))
    aucs = {k: np.asarray(v) for k, v in aucs.items()}
    ci = lambda a: [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))] if len(a) else [np.nan, np.nan]  # noqa: E731
    out = {"auc": {k: {"point": _auc(y, scores[k]), "ci": ci(aucs[k])} for k in scores},
           "one_class_draws": one_class, "n_draws": len(idx)}
    out["paired"] = {}
    for a, b in contrasts:
        if a in scores and b in scores:
            out["paired"][f"{b}_vs_{a}"] = {"delta": _auc(y, scores[b]) - _auc(y, scores[a]),
                                            "ci": ci(aucs[b] - aucs[a])}
    return out


def describe(dev: pd.DataFrame, info: dict) -> dict:
    age = pd.to_numeric(dev.age, errors="coerce")
    return {
        "n_exams": len(dev), "n_patients": int(dev.patient.nunique()),
        "malignant": int(dev.label.sum()), "benign": int((dev.label == 0).sum()),
        "prevalence": float(dev.label.mean()),
        "age_median": float(age.median()), "age_iqr": [float(age.quantile(0.25)), float(age.quantile(0.75))],
        "age_missing": int(age.isna().sum()),
        "screening": int((dev.exam_type == "screening").sum()),
        "diagnostic": int((dev.exam_type == "diagnostic").sum()),
        "fold_sizes": {int(f): {"exams": int(len(d)), "malignant": int(d.label.sum())}
                       for f, d in dev.groupby("fold")},
        "no_retained_indicator_exams": info["no_indicator_exams"],
        "vocab_size_per_fold": info["vocab_size"],
    }


def needle_only(dev: pd.DataFrame, findings, pathology, cfg) -> dict | None:
    """Labels recomputed from qualifying needle records only, then both models refit on the saved folds."""
    p = pathology[(pathology.kind == "needle") & pathology.breast_exam_id.isin(dev.breast_exam_id)]
    if p.empty:
        return None
    lab = p.groupby("breast_exam_id").sev.apply(lambda s: label_from_severities(s, cfg)).rename("needle_label")
    d = dev.merge(lab, on="breast_exam_id", how="left")
    no_needle = int((~d.breast_exam_id.isin(lab.index)).sum())
    excluded = int(d.breast_exam_id.isin(lab.index[lab.isna()]).sum())
    d = d.dropna(subset=["needle_label"]).reset_index(drop=True)
    d["needle_label"] = d.needle_label.astype(int)
    changed = d[d.needle_label != d.label]
    scores = {k: oof_scores(d, findings, cfg, k, label_col="needle_label")[0] for k in ("basic", "full")}
    bs = bootstrap(d.needle_label.values, scores, d.patient.values, cfg, [("basic", "full")])
    return {"n_exams": len(d), "n_patients": int(d.patient.nunique()), "malignant": int(d.needle_label.sum()),
            "benign": int((d.needle_label == 0).sum()), "lacked_needle_records": no_needle,
            "excluded_by_needle_rules": excluded,
            "changed_malignant_to_benign": int(((changed.label == 1) & (changed.needle_label == 0)).sum()),
            "changed_benign_to_malignant": int(((changed.label == 0) & (changed.needle_label == 1)).sum()),
            **bs}


def specimen_strata(dev: pd.DataFrame, scores: dict, cfg) -> list[dict]:
    rows = []
    for key, name in STRATA.items():
        m = (dev.specimen_kinds == key).values
        if m.sum() < 2:
            continue
        d = dev[m]
        bs = bootstrap(d.label.values, {k: scores[k][m] for k in ("basic", "full")}, d.patient.values, cfg,
                       [("basic", "full")])
        rows.append({"stratum": name, "exams": int(m.sum()), "patients": int(d.patient.nunique()),
                     "malignant": int(d.label.sum()), "benign": int((d.label == 0).sum()),
                     "basic_auc": bs["auc"]["basic"]["point"], "full_auc": bs["auc"]["full"]["point"],
                     "delta": bs["paired"]["full_vs_basic"]["delta"], "ci": bs["paired"]["full_vs_basic"]["ci"],
                     "one_class_draws": bs["one_class_draws"]})
    return rows


def run(cfg: dict, log=print) -> dict:
    dirs = out_dirs(cfg)
    exams = pd.read_csv(dirs["cohorts"] / "a_exams.csv")
    findings = pd.read_csv(dirs["cohorts"] / "a_findings.csv")
    pathology = pd.read_csv(dirs["cohorts"] / "a_pathology.csv")
    dev = exams[exams.split == "dev"].reset_index(drop=True)
    y = dev.label.values.astype(int)

    scores, info = {}, {}
    for k in MODELS:
        scores[k], info[k] = oof_scores(dev, findings, cfg, k)
    # held-out labels must not influence anything: flipping them gives identical scores
    flipped, _ = oof_scores(dev, findings, cfg, "full", flip_heldout=True)
    label_flip_identical = bool(np.allclose(flipped, scores["full"]))

    contrasts = [("basic", "full"), ("basic", "birads"), ("basic", "descriptors"),
                 ("birads", "full"), ("descriptors", "full")]
    bs = bootstrap(y, scores, dev.patient.values, cfg, contrasts)
    res = {
        "cohort": describe(dev, info["full"]),
        "label_flip_check_identical": label_flip_identical,
        "models": {k: {"label": MODELS[k], "auc": bs["auc"][k]["point"], "auc_ci": bs["auc"][k]["ci"],
                       "average_precision": float(average_precision_score(y, scores[k])),
                       "brier": float(brier_score_loss(y, scores[k]))} for k in MODELS},
        "paired": bs["paired"],
        "needle_only": needle_only(dev, findings, pathology, cfg),
        "specimen_strata": specimen_strata(dev, scores, cfg),
    }
    write_json(res, dirs["metrics"] / "a_findings_baseline.json")
    oof = dev[["breast_exam_id", "patient", "label", "fold", "specimen_kinds"]].copy()
    for k in MODELS:
        oof[f"score_{k}"] = scores[k]
    oof.to_csv(dirs["preds"] / "a_findings_oof.csv", index=False)

    t1 = pd.DataFrame([{"Model": MODELS[k], "AUC": res["models"][k]["auc"],
                        "AUC_lo": res["models"][k]["auc_ci"][0], "AUC_hi": res["models"][k]["auc_ci"][1],
                        "Delta_vs_basic": res["paired"].get(f"{k}_vs_basic", {}).get("delta", np.nan),
                        "Delta_lo": res["paired"].get(f"{k}_vs_basic", {}).get("ci", [np.nan])[0],
                        "Delta_hi": res["paired"].get(f"{k}_vs_basic", {}).get("ci", [np.nan, np.nan])[1],
                        "AP": res["models"][k]["average_precision"], "Brier": res["models"][k]["brier"]}
                       for k in MODELS])
    t1.to_csv(dirs["metrics"] / "findings_table1.csv", index=False)
    pd.DataFrame(res["specimen_strata"]).to_csv(dirs["metrics"] / "findings_table2.csv", index=False)
    for k in MODELS:
        log(f"[findings] {MODELS[k]}: AUC {res['models'][k]['auc']:.3f} "
            f"({res['models'][k]['auc_ci'][0]:.3f}-{res['models'][k]['auc_ci'][1]:.3f})")
    return res
