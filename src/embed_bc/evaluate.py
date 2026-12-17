"""Stages s5-s6: build stacks and compute every number reported in the paper.

Writes to outputs/metrics/:
    a_metrics.json            per image model and per-resolution stacks (Task A)
    a_combined.json           6-model stack: images / +exam type, age / +radiologist findings
    b_metrics.json            Task B per model + stacks
    b_metadata_baseline.json  Task B exam-type-only baseline vs image stack
    masked_vs_baseline.json   marker-reliance test (if the masked run exists)
    final_summary.csv         one row per (task, inputs) with the headline metrics
"""
from __future__ import annotations

import pandas as pd

from .metrics import (binary_at, choose_thresholds, confidence_coverage, ece, exam_level, macro_auc,
                      multiclass_metrics, paired_bootstrap_diff, patient_bootstrap, safe_auc)
from .stacking import stack
from .utils import out_dirs, run_name, write_json

A_INPUTS = {"images": "Images only", "clinical": "+ exam type, age", "reading": "+ radiologist findings"}
B_INPUTS = {"images": "Images only", "clinical": "+ exam type, age"}


def load_preds(cfg: dict, task: str, suffix: str = "") -> dict:
    dirs = out_dirs(cfg)
    preds = {}
    for r in cfg["runs"].get(task, []):
        name = run_name(task, r["backbone"], r["size"]) + suffix
        oof, test = dirs["preds"] / f"{name}_oof.csv", dirs["preds"] / f"{name}_test.csv"
        if oof.exists() and test.exists():
            preds[name] = (pd.read_csv(oof), pd.read_csv(test))
    return preds


# ------------------------------------------------------------------------------- Task A
def evaluate_binary(res: pd.DataFrame, cfg: dict, exams: pd.DataFrame | None = None) -> dict:
    ev = cfg["eval"]
    dev, test = res[res.split == "dev"], res[res.split == "test"]
    thr = choose_thresholds(dev.label, dev.prob, ev["sens_target"])
    out = {"dev_auc": safe_auc(dev.label, dev.prob), "thresholds": thr, "n_test": len(test),
           "n_test_pos": int(test.label.sum())}
    out["test_auc"] = patient_bootstrap(test, lambda d: {"auc": safe_auc(d.label, d.prob)},
                                        ev["n_bootstrap"], cfg["seed"])["auc"]
    out["operating_points"] = {}
    for name, t in thr.items():
        point = binary_at(test.label, test.prob, t)
        cis = patient_bootstrap(test, lambda d, t=t: {k: v for k, v in binary_at(d.label, d.prob, t).items()
                                                       if k in ("accuracy", "sensitivity", "specificity", "ppv", "npv")},
                                max(200, ev["n_bootstrap"] // 4), cfg["seed"])
        out["operating_points"][name] = {**point, "ci": {k: v[1:] for k, v in cis.items()}}
    out["always_benign_accuracy"] = float(1 - test.label.mean())
    out["confidence_coverage"] = confidence_coverage(test.label, test.prob, ev["confidence"])
    out["test_ece"] = ece(test.label.values, test.prob.values)
    if exams is not None:
        out["subgroups"] = subgroup_auc(test, exams)
    return out


def subgroup_auc(test: pd.DataFrame, exams: pd.DataFrame) -> dict:
    t = test.merge(exams[["breast_exam_id", "age", "race", "manufacturer"]], on="breast_exam_id", how="left")
    t["age_band"] = pd.cut(pd.to_numeric(t.age, errors="coerce"), [0, 50, 60, 70, 120],
                           labels=["<50", "50-59", "60-69", "70+"], right=False).astype(str)
    out = {}
    for col in ["age_band", "race", "manufacturer"]:
        out[col] = {}
        for g, d in t.groupby(col):
            if len(d) >= 20:
                out[col][str(g)] = {"n": len(d), "pos": int(d.label.sum()), "auc": safe_auc(d.label, d.prob)}
    return out


def evaluate_task_a(cfg: dict, log=print) -> dict:
    dirs = out_dirs(cfg)
    exams = pd.read_csv(dirs["cohorts"] / "a_exams.csv")
    findings = pd.read_csv(dirs["cohorts"] / "a_findings.csv")
    preds = load_preds(cfg, "a")
    if not preds:
        log("Task A: no finished image models yet"); return {}
    per_model = {}
    for name, (oof, test) in preds.items():
        res = exams[["breast_exam_id", "patient", "label", "split", "fold"]].merge(
            exam_level(pd.concat([oof, test]), ["prob"])[["breast_exam_id", "prob"]], on="breast_exam_id")
        per_model[name] = evaluate_binary(res, cfg)
        res.to_csv(dirs["preds"] / f"exam_{name}.csv", index=False)
    # per-resolution image-only stacks
    by_res = {}
    for name in preds:
        by_res.setdefault(name.split("_")[-1], []).append(name)
    for res_key, names in by_res.items():
        if len(names) > 1:
            r = stack(exams, preds, 1, "images", names, cfg=cfg)
            per_model[f"stack_{res_key}"] = evaluate_binary(r, cfg)
    write_json(per_model, dirs["metrics"] / "a_metrics.json")

    combined = {}
    for key, label in A_INPUTS.items():
        r = stack(exams, preds, 1, key, findings=findings, cfg=cfg)
        r.to_csv(dirs["preds"] / f"stack_a_{key}.csv", index=False)
        combined[key] = {"label": label, "models": list(preds), **evaluate_binary(r, cfg, exams)}
        log(f"Task A {label}: dev AUC {combined[key]['dev_auc']:.3f}  test AUC {combined[key]['test_auc'][0]:.3f}")
    write_json(combined, dirs["metrics"] / "a_combined.json")
    return combined


# ------------------------------------------------------------------------------- Task B
def evaluate_multiclass(res: pd.DataFrame, cfg: dict) -> dict:
    classes = cfg["task_b"]["classes"]
    cols = [f"p{c}" for c in range(len(classes))]
    dev, test = res[res.split == "dev"], res[res.split == "test"]

    def fn(d):
        m = multiclass_metrics(d.label.values, d[cols].values, classes)
        return {k: m[k] for k in ("accuracy", "balanced_accuracy", "macro_auc")}

    full = multiclass_metrics(test.label.values, test[cols].values, classes)
    return {"dev": fn(dev), "test": full,
            "test_ci": patient_bootstrap(test, fn, max(200, cfg["eval"]["n_bootstrap"] // 4), cfg["seed"]),
            "n_test": len(test)}


def evaluate_task_b(cfg: dict, log=print) -> dict:
    dirs = out_dirs(cfg)
    exams = pd.read_csv(dirs["cohorts"] / "b_exams.csv")
    preds = load_preds(cfg, "b")
    if not preds:
        log("Task B: no finished image models yet"); return {}
    n = len(cfg["task_b"]["classes"])
    cols = [f"p{c}" for c in range(n)]
    out = {"per_model": {}, "stacks": {}}
    per_model_res = {}
    for name, (oof, test) in preds.items():
        res = exams[["breast_exam_id", "patient", "label", "split", "fold"]].merge(
            exam_level(pd.concat([oof, test]), cols)[["breast_exam_id"] + cols], on="breast_exam_id")
        per_model_res[name] = res
        out["per_model"][name] = evaluate_multiclass(res, cfg)
    stacks = {}
    for key, label in B_INPUTS.items():
        r = stack(exams, preds, n, key, cfg=cfg)
        r.to_csv(dirs["preds"] / f"stack_b_{key}.csv", index=False)
        stacks[key] = r
        out["stacks"][key] = {"label": label, **evaluate_multiclass(r, cfg)}
        log(f"Task B {label}: test acc {out['stacks'][key]['test']['accuracy']:.3f}  "
            f"macro AUC {out['stacks'][key]['test']['macro_auc']:.3f}")
    # does the image stack beat ConvNeXt-Tiny alone? (paired patient bootstrap on test accuracy)
    cnx = [k for k in per_model_res if "convnext" in k]
    if cnx:
        a = per_model_res[cnx[0]].set_index("breast_exam_id")
        s = stacks["images"].set_index("breast_exam_id")
        d = s.loc[s.split == "test", ["patient", "label"]].copy()
        d["pred_a"] = a.loc[d.index, cols].values.argmax(1)
        d["pred_b"] = s.loc[d.index, cols].values.argmax(1)
        acc = lambda df, c: float((df[c] == df.label).mean())  # noqa: E731
        out["stack_vs_convnext"] = paired_bootstrap_diff(d.reset_index(), "pred_a", "pred_b",
                                                         cfg["eval"]["n_bootstrap"], cfg["seed"], metric=acc)
    write_json(out, dirs["metrics"] / "b_metrics.json")

    meta = stack(exams, preds, n, "metadata_only", cfg=cfg)
    md, sd = meta[meta.split == "dev"], stacks["images"][stacks["images"].split == "dev"]
    baseline = {
        "metadata_only_dev": {"accuracy": float((md[cols].values.argmax(1) == md.label).mean()),
                              "macro_auc": macro_auc(md.label.values, md[cols].values)},
        "image_stack_dev": {"accuracy": float((sd[cols].values.argmax(1) == sd.label).mean()),
                            "macro_auc": macro_auc(sd.label.values, sd[cols].values)},
    }
    write_json(baseline, dirs["metrics"] / "b_metadata_baseline.json")
    return out


# ------------------------------------------------------------------------- marker test
def evaluate_markers(cfg: dict, log=print) -> dict | None:
    dirs = out_dirs(cfg)
    backbone = cfg["eval"].get("marker_backbone", "convnext_tiny")
    base, masked = load_preds(cfg, "a"), load_preds(cfg, "a", "_masked")
    pairs = [(k, k + "_masked") for k in base if backbone in k and k + "_masked" in masked]
    if not pairs:
        return None
    k, km = pairs[0]
    b = exam_level(base[k][0], ["prob"]).rename(columns={"prob": "p_base"})
    m = exam_level(masked[km][0], ["prob"])[["breast_exam_id", "prob"]].rename(columns={"prob": "p_mask"})
    d = b.merge(m, on="breast_exam_id")
    res = {"run": k, "dev_auc_baseline": safe_auc(d.label, d.p_base), "dev_auc_masked": safe_auc(d.label, d.p_mask),
           **paired_bootstrap_diff(d, "p_base", "p_mask", cfg["eval"]["n_bootstrap"], cfg["seed"])}
    write_json(res, dirs["metrics"] / "masked_vs_baseline.json")
    log(f"Marker test: dev AUC {res['dev_auc_baseline']:.4f} -> {res['dev_auc_masked']:.4f} (delta {res['delta']:+.4f})")
    return res


# --------------------------------------------------------------------------- summary
def final_summary(cfg: dict) -> pd.DataFrame:
    from .utils import read_json

    dirs = out_dirs(cfg)
    rows = []
    fa = dirs["metrics"] / "a_combined.json"
    if fa.exists():
        for key, r in read_json(fa).items():
            op = r["operating_points"]["max_accuracy"]
            rows.append({"task": "A", "inputs": r["label"], "test_auc": r["test_auc"][0],
                         "test_auc_lo": r["test_auc"][1], "test_auc_hi": r["test_auc"][2],
                         "accuracy": op["accuracy"], "sensitivity": op["sensitivity"],
                         "specificity": op["specificity"], "ppv": op["ppv"], "npv": op["npv"],
                         "dev_auc": r["dev_auc"], "n_test": r["n_test"]})
    fb = dirs["metrics"] / "b_metrics.json"
    if fb.exists():
        for key, r in read_json(fb)["stacks"].items():
            rows.append({"task": "B", "inputs": r["label"], "accuracy": r["test"]["accuracy"],
                         "balanced_accuracy": r["test"]["balanced_accuracy"], "macro_auc": r["test"]["macro_auc"],
                         "n_test": r["n_test"]})
    df = pd.DataFrame(rows)
    df.to_csv(dirs["metrics"] / "final_summary.csv", index=False)
    return df
