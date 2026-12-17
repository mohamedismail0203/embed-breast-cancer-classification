#!/usr/bin/env python
"""Print a Markdown table comparing your reproduced numbers with the paper's.

    python scripts/compare_with_paper.py --config configs/colab_full.yaml > docs/reproduced_results.md
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from embed_bc.config import load_config  # noqa: E402


def fmt(x, pct=False):
    if x is None or x != x:
        return "-"
    return f"{100 * x:.1f}%" if pct else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/colab_full.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    ref = json.loads((ROOT / "configs" / "paper_reference.json").read_text())
    m = Path(cfg["paths"]["out_dir"]) / "metrics"
    fm, fb = ref["findings_manuscript"], m / "a_findings_baseline.json"
    print("## Task A structured-findings study (manuscript v2, development out-of-fold)\n")
    print("| Quantity | Manuscript | Ours |")
    print("|---|---|---|")
    if fb.exists():
        r = json.loads(fb.read_text())
        ci = lambda v: f"{fmt(v[0])}-{fmt(v[1])}"  # noqa: E731
        print(f"| Exams / patients / malignant | {fm['cohort']['n_exams']} / {fm['cohort']['n_patients']} / "
              f"{fm['cohort']['malignant']} | {r['cohort']['n_exams']} / {r['cohort']['n_patients']} / {r['cohort']['malignant']} |")
        for k, mm in fm["models"].items():
            o = r["models"][k]
            print(f"| AUC {o['label']} | {fmt(mm['auc'])} ({ci(mm['auc_ci'])}) | {fmt(o['auc'])} ({ci(o['auc_ci'])}) |")
        for k in ("basic", "full"):
            print(f"| AP / Brier {k} | {fmt(fm['models'][k]['average_precision'])} / {fmt(fm['models'][k]['brier'])} | "
                  f"{fmt(r['models'][k]['average_precision'])} / {fmt(r['models'][k]['brier'])} |")
        for k, v in fm["paired"].items():
            o = r["paired"].get(k)
            if o:
                print(f"| Paired {k.replace('_', ' ')} | {v['delta']:+.3f} ({ci(v['ci'])}) | {o['delta']:+.3f} ({ci(o['ci'])}) |")
        if r.get("needle_only"):
            n, mn = r["needle_only"], fm["needle_only"]
            d = n["paired"]["full_vs_basic"]
            print(f"| Needle-only exams / malignant | {mn['n_exams']} / {mn['malignant']} | {n['n_exams']} / {n['malignant']} |")
            print(f"| Needle-only gain | {mn['delta']:+.3f} ({ci(mn['delta_ci'])}) | {d['delta']:+.3f} ({ci(d['ci'])}) |")
    print("\n## Task A: malignant vs benign (test set)\n")
    print("| Inputs | Paper AUC | Ours AUC (95% CI) | Paper acc | Ours acc | Paper sens | Ours sens | Paper spec | Ours spec |")
    print("|---|---|---|---|---|---|---|---|---|")
    if (m / "a_combined.json").exists():
        for r in json.loads((m / "a_combined.json").read_text()).values():
            p, op = ref["task_a"].get(r["label"], {}), r["operating_points"]["max_accuracy"]
            auc = r["test_auc"]
            print(f"| {r['label']} | {fmt(p.get('test_auc'))} | {fmt(auc[0])} ({fmt(auc[1])}-{fmt(auc[2])}) | "
                  f"{fmt(p.get('accuracy'), 1)} | {fmt(op['accuracy'], 1)} | {fmt(p.get('sensitivity'), 1)} | "
                  f"{fmt(op['sensitivity'], 1)} | {fmt(p.get('specificity'), 1)} | {fmt(op['specificity'], 1)} |")
    print("\n## Task B: BI-RADS (test set)\n")
    print("| Inputs | Paper acc | Ours acc | Paper bal. acc | Ours bal. acc | Paper macro AUC | Ours macro AUC |")
    print("|---|---|---|---|---|---|---|")
    if (m / "b_metrics.json").exists():
        for r in json.loads((m / "b_metrics.json").read_text())["stacks"].values():
            p, t = ref["task_b"].get(r["label"], {}), r["test"]
            print(f"| {r['label']} | {fmt(p.get('accuracy'), 1)} | {fmt(t['accuracy'], 1)} | "
                  f"{fmt(p.get('balanced_accuracy'), 1)} | {fmt(t['balanced_accuracy'], 1)} | "
                  f"{fmt(p.get('macro_auc'))} | {fmt(t['macro_auc'])} |")


if __name__ == "__main__":
    main()
