#!/usr/bin/env python
"""Create a small synthetic dataset with the same table layout as EMBED, so the whole pipeline
can be tested without data access. Images are random textures; "malignant" breasts get a
bright blob so the models have something to learn. NOT real data."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embed_bc.cohort import png_relpath  # noqa: E402


def fake_image(rng, size_hw, malignant: bool, birads: int, screening: bool) -> np.ndarray:
    H, W = size_hw
    yy, xx = np.mgrid[0:H, 0:W]
    breast = ((xx / (0.8 * W)) ** 2 + ((yy - H / 2) / (0.45 * H)) ** 2) < 1
    img = np.zeros((H, W), np.float32)
    img[breast] = 90 + 30 * rng.standard_normal(breast.sum())
    img = cv2.GaussianBlur(img, (0, 0), 1.5)
    if malignant or birads >= 4:
        cx, cy = rng.integers(W // 8, W // 2), rng.integers(H // 4, 3 * H // 4)
        cv2.circle(img, (int(cx), int(cy)), max(2, H // 16), 220, -1)
    if not screening:  # diagnostic exams carry a marker, like the real shortcut in EMBED
        cv2.rectangle(img, (W - 10, 4), (W - 4, 10), 255, -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synth")
    ap.add_argument("--patients", type=int, default=240)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    clin_rows, meta_rows = [], []
    letters = ["A", "N", "B", "P", "S", "M", "K"]
    acc = 1000
    for p in range(a.patients):
        pid = 10_000 + p
        age = int(rng.integers(35, 85))
        race = rng.choice(["African American  or Black", "Caucasian or White", "Asian", "Unknown"])
        sex = "M" if rng.random() < 0.02 else "F"
        for e in range(int(rng.integers(1, 4))):
            acc += 1
            date = pd.Timestamp("2015-01-01") + pd.Timedelta(days=int(rng.integers(0, 2000)))
            screening = rng.random() < 0.6
            desc = "MG Screening Bilateral" if screening else "MG Diagnostic Left"
            for side in ["L", "R"]:
                biopsy = rng.random() < (0.15 if screening else 0.5)
                malignant = biopsy and rng.random() < 0.35
                birads = int(rng.choice([0, 1, 2, 3])) if screening else int(rng.choice([4, 5]) if biopsy else rng.choice([1, 2, 3]))
                if malignant and rng.random() < 0.05:
                    birads = 6  # "known biopsy-proven" - must never be used as a predictor
                row = {"empi_anon": pid, "acc_anon": acc, "study_date_anon": date.date(), "desc": desc,
                       "side": side, "asses": letters[birads], "age_at_study": age, "RACE_DESC": race,
                       "ETHNIC_GROUP_DESC": "Non-Hispanic", "GENDER_DESC": sex, "tissueden": int(rng.integers(1, 5)),
                       "massshape": rng.choice(["O", "R", "S", np.nan]), "massmargin": rng.choice(["D", "M", np.nan]),
                       "massdens": np.nan, "calcfind": rng.choice(["A", "P", "F", np.nan] if malignant else ["A", np.nan, np.nan]),
                       "calcdistri": rng.choice(["G", "C", np.nan]), "otherfind": rng.choice(["AS", np.nan, np.nan]),
                       "bside": np.nan, "procdate_anon": np.nan, "path_severity": np.nan, "type": np.nan}
                if biopsy:
                    row.update(bside=side, procdate_anon=(date + pd.Timedelta(days=int(rng.integers(5, 60)))).date(),
                               path_severity=int(rng.choice([0, 1])) if malignant else int(rng.choice([4, 4, 4, 2])),
                               type=rng.choice(["Core needle biopsy", "Core needle biopsy", "Lumpectomy"]))
                clin_rows.append(row)
                types = [["2D"], ["2D", "C-view"], ["C-view"]][rng.choice(3, p=[0.6, 0.3, 0.1])]
                for view in ["CC", "MLO"]:
                    for itype in types:
                        path = f"/mnt/NAS/cohort_1/{pid}/{acc}/{side}{view}_{itype}_{acc}.dcm"
                        meta_rows.append({"empi_anon": pid, "acc_anon": acc, "anon_dicom_path": path,
                                          "ImageLateralityFinal": side, "FinalImageType": itype, "ViewPosition": view,
                                          "spot_mag": 0, "Manufacturer": rng.choice(["HOLOGIC, Inc.", "GE MEDICAL SYSTEMS"])})
                        for task in ("a", "b"):
                            f = out / "png" / png_relpath(task, path, pid, acc)
                            f.parent.mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(f), fake_image(rng, (128, 96), malignant, birads, screening))
    pd.DataFrame(clin_rows).to_csv(out / "tables" / "EMBED_OpenData_clinical_reduced.csv", index=False)
    pd.DataFrame(meta_rows).to_csv(out / "tables" / "EMBED_OpenData_metadata_reduced.csv", index=False)
    print(f"synthetic data written to {out}: {len(clin_rows)} clinical rows, {len(meta_rows)} images")


if __name__ == "__main__":
    main()
