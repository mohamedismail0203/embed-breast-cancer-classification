#!/usr/bin/env python
"""End-to-end pipeline. Stages can be run one at a time (useful across Colab sessions).

    s0  download EMBED tables from S3
    s1  build Task A / Task B cohorts and patient-level splits
    f1  Task A structured-findings study (manuscript v2) - tables only, no images or GPU needed
    s2  download DICOMs for the cohorts and convert them to PNGs (streamed, resumable)
    s3  train image models (K folds each, resumable)
    s4  Grad-CAM overlays for the best Task A models (private output)
    s5  stacking + evaluation (all numbers in the report)
    s6  marker-reliance test summary (needs the masked run, see README)
    s7  figures + final_summary.csv

Examples
    python scripts/run_pipeline.py --config configs/colab_full.yaml --stages s0 s1 f1     # manuscript results
    python scripts/run_pipeline.py --config configs/colab_full.yaml --stages s2
    python scripts/run_pipeline.py --config configs/colab_full.yaml --stages s3 --task a --run 0
    python scripts/run_pipeline.py --config configs/colab_full.yaml --stages s5 s7
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embed_bc import cohort, evaluate, findings_baseline, plots  # noqa: E402
from embed_bc.config import load_config, save_config  # noqa: E402
from embed_bc.utils import out_dirs, seed_everything, write_json  # noqa: E402

ALL = ["s0", "s1", "f1", "s2", "s3", "s5", "s7"]


def tasks(cfg, only=None):
    t = [k for k in ("a", "b") if cfg[f"task_{k}"]["enabled"]]
    return [k for k in t if only in (None, k)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.environ.get("EMBED_CONFIG", "configs/colab_full.yaml"))
    ap.add_argument("--stages", nargs="+", default=ALL)
    ap.add_argument("--task", choices=["a", "b"], default=None, help="restrict to one task")
    ap.add_argument("--run", type=int, nargs="*", default=None, help="indices into runs.<task> (s3)")
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="fold indices to train (s3)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key.sub=value")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    dirs = out_dirs(cfg)
    save_config(cfg, dirs["root"] / "config_used.json")

    if "s0" in args.stages:
        from embed_bc.download import download_tables
        print("[s0] tables:", [p.name for p in download_tables(cfg)])

    if "s1" in args.stages:
        clin, meta = cohort.load_tables(cfg)
        builders = {"a": cohort.build_task_a, "b": cohort.build_task_b}
        for t in tasks(cfg, args.task):
            out = builders[t](clin, meta, cfg)
            images, exams = out[0], out[1]
            if t == "a":
                out[2].to_csv(dirs["cohorts"] / "a_findings.csv", index=False)
                out[3].to_csv(dirs["cohorts"] / "a_pathology.csv", index=False)
            images.to_csv(dirs["cohorts"] / f"{t}_images.csv", index=False)
            exams.to_csv(dirs["cohorts"] / f"{t}_exams.csv", index=False)
            summary = cohort.summarize(images, exams)
            write_json(summary, dirs["cohorts"] / f"{t}_summary.json")
            print(f"[s1] task {t}: {summary}")

    if "f1" in args.stages and "a" in tasks(cfg, args.task):
        findings_baseline.run(cfg)

    if "s2" in args.stages:
        import pandas as pd

        from embed_bc.download import check_key_mapping, download_images, pack_pngs, unpack_pngs
        for t in tasks(cfg, args.task):
            if unpack_pngs(cfg, t):
                print(f"[s2] task {t}: restored PNGs from archive")
            images = pd.read_csv(dirs["cohorts"] / f"{t}_images.csv")
            missing = images[~images.png.map(lambda p: (Path(cfg["paths"]["png_dir"]) / p).exists())]
            if len(missing):
                check_key_mapping(missing, cfg)
                errors = download_images(missing, t, cfg)
                (dirs["cohorts"] / f"{t}_download_errors.txt").write_text("\n".join(errors))
                print(f"[s2] task {t}: {len(errors)} errors")
                if (arch := pack_pngs(cfg, t)) is not None:
                    print(f"[s2] task {t}: archived PNGs to {arch}")

    if "s3" in args.stages:
        from embed_bc.download import unpack_pngs
        from embed_bc.train import train_run
        for t in tasks(cfg, args.task):
            unpack_pngs(cfg, t)
            runs = cfg["runs"].get(t, [])
            for i in args.run if args.run is not None else range(len(runs)):
                train_run(cfg, t, runs[i]["backbone"], runs[i]["size"], args.folds)

    if "s4" in args.stages:
        from embed_bc.gradcam import run_gradcam
        for r in cfg["runs"].get("a", []):
            try:
                run_gradcam(cfg, r["backbone"], r["size"])
            except FileNotFoundError as e:
                print(f"[s4] skipped {r}: {e}")

    if "s5" in args.stages:
        if "a" in tasks(cfg, args.task):
            evaluate.evaluate_task_a(cfg)
        if "b" in tasks(cfg, args.task):
            evaluate.evaluate_task_b(cfg)

    if "s6" in args.stages:
        if evaluate.evaluate_markers(cfg) is None:
            print("[s6] no masked run found; train one with --set train.mask_markers=true (see README)")

    if "s7" in args.stages:
        print(evaluate.final_summary(cfg).to_string(index=False))
        plots.make_all(cfg)


if __name__ == "__main__":
    main()
