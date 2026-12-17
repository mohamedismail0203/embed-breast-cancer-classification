"""Stage s7: figures. None of these contain EMBED pixels, so they are safe to publish.
(Grad-CAM overlays are written separately to outputs/private/ by gradcam.py.)"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from .utils import out_dirs, read_json  # noqa: E402

COLORS = ["#2a6fdb", "#e07a1f", "#2f9e44", "#c2255c", "#7048e8", "#0c8599"]
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_ablation_a(metrics_dir: Path, fig_dir: Path):
    comb = read_json(metrics_dir / "a_combined.json")
    labels = [v["label"] for v in comb.values()]
    auc = np.array([v["test_auc"] for v in comb.values()])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(labels, auc[:, 0], yerr=[auc[:, 0] - auc[:, 1], auc[:, 2] - auc[:, 0]], capsize=5,
           color=COLORS[: len(labels)])
    for i, a in enumerate(auc[:, 0]):
        ax.text(i, a + 0.005, f"{a:.3f}", ha="center", va="bottom")
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("Test AUC-ROC (95% CI)"); ax.set_title("Task A: AUC as inputs are added")
    _save(fig, fig_dir / "final" / "a_ablation_auc.png")


def fig_roc_a(preds_dir: Path, fig_dir: Path, metrics_dir: Path):
    comb = read_json(metrics_dir / "a_combined.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for i, (key, v) in enumerate(comb.items()):
        r = pd.read_csv(preds_dir / f"stack_a_{key}.csv"); t = r[r.split == "test"]
        fpr, tpr, _ = roc_curve(t.label, t.prob)
        axes[0].plot(fpr, tpr, color=COLORS[i], label=f"{v['label']} (AUC {v['test_auc'][0]:.3f})")
        p, rc, _ = precision_recall_curve(t.label, t.prob)
        axes[1].plot(rc, p, color=COLORS[i], label=v["label"])
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(xlabel="1 - specificity", ylabel="Sensitivity", title="ROC, Task A test")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall, Task A test")
    axes[0].legend(loc="lower right", fontsize=8); axes[1].legend(fontsize=8)
    _save(fig, fig_dir / "a" / "roc_pr_combined.png")


def fig_confusion_a(metrics_dir: Path, fig_dir: Path):
    comb = read_json(metrics_dir / "a_combined.json")
    fig, axes = plt.subplots(1, len(comb), figsize=(4 * len(comb), 3.6))
    for ax, v in zip(np.atleast_1d(axes), comb.values()):
        op = v["operating_points"]["max_accuracy"]
        cm = np.array([[op["tn"], op["fp"]], [op["fn"], op["tp"]]])
        ax.imshow(cm, cmap="Blues"); ax.grid(False)
        for (r, c), n in np.ndenumerate(cm):
            ax.text(c, r, str(n), ha="center", va="center", color="white" if n > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["benign", "malignant"]); ax.set_yticks([0, 1], ["benign", "malignant"])
        ax.set(xlabel="Predicted", ylabel="True", title=f"{v['label']}\nthr={op['threshold']:.2f}")
    _save(fig, fig_dir / "a" / "confusion_max_accuracy.png")


def fig_calibration_coverage_a(preds_dir: Path, fig_dir: Path, key: str = "reading"):
    r = pd.read_csv(preds_dir / f"stack_a_{key}.csv"); t = r[r.split == "test"]
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(t.prob, bins) - 1, 0, 9)
    xs = [t.prob[idx == b].mean() for b in range(10) if (idx == b).any()]
    ys = [t.label[idx == b].mean() for b in range(10) if (idx == b).any()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8); axes[0].plot(xs, ys, "o-", color=COLORS[0])
    axes[0].set(xlabel="Predicted probability", ylabel="Observed cancer rate", title="Calibration (test)")
    confs = np.linspace(0.5, 0.99, 50)
    cov, acc = [], []
    for c in confs:
        keep = np.abs(t.prob - 0.5) >= c - 0.5
        cov.append(keep.mean()); acc.append(((t.prob[keep] >= 0.5) == t.label[keep]).mean() if keep.any() else np.nan)
    axes[1].plot(cov, acc, color=COLORS[1])
    axes[1].set(xlabel="Coverage (fraction of exams kept)", ylabel="Accuracy on kept exams",
                title="Coverage vs accuracy (test)")
    _save(fig, fig_dir / "a" / "calibration_coverage.png")


def fig_per_model(metrics_dir: Path, fig_dir: Path, task: str):
    if task == "a":
        m = read_json(metrics_dir / "a_metrics.json")
        names, vals = list(m), [m[k]["test_auc"][0] for k in m]
        ylabel = "Test AUC"
    else:
        m = read_json(metrics_dir / "b_metrics.json")["per_model"]
        names, vals = list(m), [m[k]["test"]["macro_auc"] for k in m]
        ylabel = "Test macro AUC"
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(names)), 3.8))
    ax.bar(range(len(names)), vals, color=COLORS[0])
    ax.set_xticks(range(len(names)), [n.replace(f"{task}_", "") for n in names], rotation=35, ha="right")
    ax.set_ylim(0.5, 1.0); ax.set_ylabel(ylabel); ax.set_title(f"Task {task.upper()}: per-model comparison")
    _save(fig, fig_dir / task / "per_model.png")


def fig_training_curves(runs_dir: Path, fig_dir: Path, task: str):
    runs = sorted(p for p in runs_dir.glob(f"{task}_*") if p.is_dir())
    if not runs:
        return
    fig, axes = plt.subplots(len(runs), 2, figsize=(10, 2.6 * len(runs)), squeeze=False)
    for row, run in zip(axes, runs):
        for f, h in enumerate(sorted(run.glob("fold*/history.csv"))):
            d = pd.read_csv(h)
            row[0].plot(d.epoch, d.train_loss, color=COLORS[f % 6], lw=1)
            row[0].plot(d.epoch, d.val_loss, color=COLORS[f % 6], lw=1, ls="--")
            row[1].plot(d.epoch, d.val_metric, color=COLORS[f % 6], lw=1, label=f"fold {f}")
        row[0].set(title=f"{run.name}: loss (solid train, dashed val)", xlabel="epoch")
        row[1].set(title=f"{run.name}: val {'AUC' if task == 'a' else 'macro AUC'}", xlabel="epoch")
        row[1].legend(fontsize=7)
    _save(fig, fig_dir / task / "training_curves.png")


def fig_task_b(metrics_dir: Path, preds_dir: Path, fig_dir: Path, classes):
    m = read_json(metrics_dir / "b_metrics.json")["stacks"]
    key = "clinical" if "clinical" in m else "images"
    cm = np.array(m[key]["test"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.imshow(cm, cmap="Blues"); ax.grid(False)
    for (r, c), n in np.ndenumerate(cm):
        ax.text(c, r, str(n), ha="center", va="center", fontsize=8, color="white" if n > cm.max() / 2 else "black")
    ax.set_xticks(range(len(classes)), classes); ax.set_yticks(range(len(classes)), classes)
    ax.set(xlabel="Predicted BI-RADS", ylabel="True BI-RADS", title=f"BI-RADS confusion (test, {m[key]['label']})")
    _save(fig, fig_dir / "b" / "confusion.png")

    r = pd.read_csv(preds_dir / f"stack_b_{key}.csv"); t = r[r.split == "test"]
    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    for i, c in enumerate(classes):
        y = (t.label == c).astype(int)
        if 0 < y.sum() < len(y):
            fpr, tpr, _ = roc_curve(y, t[f"p{i}"])
            ax.plot(fpr, tpr, color=COLORS[i % 6], label=f"BI-RADS {c}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.legend(fontsize=8)
    ax.set(xlabel="1 - specificity", ylabel="Sensitivity", title="One-vs-rest ROC (test)")
    _save(fig, fig_dir / "b" / "roc_ovr.png")

    pc = m[key]["test"]["per_class"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    x = np.arange(len(pc)); w = 0.27
    for j, k in enumerate(["precision", "recall", "f1"]):
        ax.bar(x + (j - 1) * w, [pc[c][k] for c in pc], w, label=k, color=COLORS[j])
    ax.set_xticks(x, [f"BI-RADS {c}" for c in pc]); ax.legend(); ax.set_title("Per-class metrics (test)")
    _save(fig, fig_dir / "b" / "per_class.png")

    base = metrics_dir / "b_metadata_baseline.json"
    if base.exists():
        b = read_json(base)
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
        for ax, k in zip(axes, ["accuracy", "macro_auc"]):
            ax.bar(["Exam type only", "Image stack"], [b["metadata_only_dev"][k], b["image_stack_dev"][k]],
                   color=[COLORS[1], COLORS[0]])
            ax.set_title(f"Dev {k.replace('_', ' ')}")
        fig.suptitle("BI-RADS shortcut: exam type alone vs image stack")
        _save(fig, fig_dir / "final" / "b_shortcut.png")


def fig_findings(metrics_dir: Path, preds_dir: Path, fig_dir: Path):
    """Manuscript Figure 2 (ROC + PR, pooled out-of-fold) and Figure 3 (paired AUC differences)."""
    res = read_json(metrics_dir / "a_findings_baseline.json")
    oof = pd.read_csv(preds_dir / "a_findings_oof.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for i, k in enumerate(["basic", "full"]):
        m = res["models"][k]
        fpr, tpr, _ = roc_curve(oof.label, oof[f"score_{k}"])
        axes[0].plot(fpr, tpr, color=COLORS[i], label=f"{m['label']} (AUC {m['auc']:.3f})")
        p, r, _ = precision_recall_curve(oof.label, oof[f"score_{k}"])
        axes[1].plot(r, p, color=COLORS[i], label=f"{m['label']} (AP {m['average_precision']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    axes[1].axhline(oof.label.mean(), color="k", ls=":", lw=0.8)
    axes[0].set(xlabel="1 - specificity", ylabel="Sensitivity", title="A  ROC (out-of-fold, development)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="B  Precision-recall")
    for ax in axes:
        ax.legend(fontsize=7, loc="lower right" if ax is axes[0] else "upper right")
    _save(fig, fig_dir / "findings" / "fig2_roc_pr.png")

    names = {"full_vs_basic": "Full vs basic", "birads_vs_basic": "BI-RADS only vs basic",
             "descriptors_vs_basic": "Descriptors only vs basic", "full_vs_birads": "Full vs BI-RADS only",
             "full_vs_descriptors": "Full vs descriptors only"}
    rows = [(names[k], v["delta"], v["ci"]) for k, v in res["paired"].items() if k in names]
    if res.get("needle_only"):
        v = res["needle_only"]["paired"]["full_vs_basic"]
        rows.append(("Full vs basic, needle-only refit", v["delta"], v["ci"]))
    fig, ax = plt.subplots(figsize=(6.5, 0.5 * len(rows) + 1.2))
    for i, (n, d, ci) in enumerate(rows[::-1]):
        ax.errorbar(d, i, xerr=[[d - ci[0]], [ci[1] - d]], fmt="o", color=COLORS[0], capsize=4)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.set(xlabel="Paired AUC difference (95% patient-cluster bootstrap CI)", title="Paired differences in AUC")
    _save(fig, fig_dir / "findings" / "fig3_paired_differences.png")


def make_all(cfg: dict, log=print):
    d = out_dirs(cfg)
    m, p, f = d["metrics"], d["preds"], d["figures"]
    if (m / "a_combined.json").exists():
        fig_ablation_a(m, f); fig_roc_a(p, f, m); fig_confusion_a(m, f)
        fig_calibration_coverage_a(p, f); fig_per_model(m, f, "a")
    if (m / "b_metrics.json").exists():
        fig_per_model(m, f, "b"); fig_task_b(m, p, f, cfg["task_b"]["classes"])
    if (m / "a_findings_baseline.json").exists():
        fig_findings(m, p, f)
    for t in ("a", "b"):
        fig_training_curves(d["runs"], f, t)
    log(f"figures written to {f}")
