"""Build the Task A (malignant vs benign) and Task B (BI-RADS) cohorts from the EMBED tables.

Unit of analysis is the *breast exam*: one exam (acc_anon) x one breast (L/R).
Outputs (written by stage s1):
    cohorts/{task}_images.csv  one row per image  (path, label, split, fold, ...)
    cohorts/{task}_exams.csv   one row per breast exam (label, split, fold, age, exam type, demographics)
    cohorts/a_findings.csv     Task A radiologist findings as (breast_exam_id, token) pairs
    cohorts/a_pathology.csv    Task A pathology records inside the 1-180 day window (severity, specimen kind)
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# BI-RADS letter codes used in EMBED `asses`
ASSES_LETTER_TO_BIRADS = {"A": 0, "N": 1, "B": 2, "P": 3, "S": 4, "M": 5, "K": 6}
# Clinical severity order used to pick the *worst* assessment for a breast exam
BIRADS_SEVERITY = {1: 0, 2: 1, 3: 2, 0: 3, 4: 4, 5: 5, 6: 6}


# --------------------------------------------------------------------------- helpers
def load_tables(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    tdir = Path(cfg["paths"]["tables_dir"])
    clin = pd.read_csv(tdir / cfg["s3"]["clinical_file"], low_memory=False)
    meta = pd.read_csv(tdir / cfg["s3"]["metadata_file"], low_memory=False)
    return clin, meta


def asses_to_birads(x) -> float:
    if pd.isna(x):
        return np.nan
    s = str(x).strip().upper()
    if s in ASSES_LETTER_TO_BIRADS:
        return float(ASSES_LETTER_TO_BIRADS[s])
    try:
        return float(int(float(s)))
    except ValueError:
        return np.nan


def exam_type(desc) -> str:
    """Binary exam type as in the manuscript: descriptions containing "screen" are screening,
    everything else is diagnostic."""
    return "screening" if "screen" in str(desc).lower() else "diagnostic"


def embed_fold(patient_id, n: int) -> int:
    """Deterministic patient -> fold assignment (stable across machines and pandas versions)."""
    h = hashlib.md5(str(patient_id).encode()).hexdigest()
    return int(h, 16) % n


def png_relpath(task: str, dicom_path: str, patient, exam) -> str:
    stem = Path(str(dicom_path).replace("\\", "/")).stem
    return f"{task}/{patient}/{exam}/{stem}.png"


def select_images(meta: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Eligible CC/MLO images, no spot/magnification, one image per breast x accession x view
    (native 2D preferred, C-view used only when no 2D image exists)."""
    c, im = cfg["columns"], cfg["images"]
    m = meta.copy()
    if c["img_type"] in m:
        m = m[m[c["img_type"]].isin(im["image_types"])]
    if c["view"] in m and im.get("views"):
        m = m[m[c["view"]].astype(str).str.upper().isin([v.upper() for v in im["views"]])]
    if im.get("exclude_spot_mag") and c["spot_mag"] in m:
        m = m[pd.to_numeric(m[c["spot_mag"]], errors="coerce").fillna(0) != 1]
    m = m[m[c["img_laterality"]].isin(["L", "R"])]
    if c["img_type"] in m and im.get("prefer_image_type"):
        m = m.assign(_pref=(m[c["img_type"]] != im["prefer_image_type"]).astype(int))
        m = m.sort_values(["_pref", c["dicom_path"]])
        m = m.drop_duplicates([c["exam"], c["img_laterality"], c["view"]])
        m = m.drop(columns="_pref")
    return m


def female_patients(clin: pd.DataFrame, cfg: dict):
    """Set of patients recorded as female, or None when the table has no sex column."""
    col = cfg["columns"].get("sex")
    if not col or col not in clin:
        print(f"[cohort] no '{col}' column, sex filter skipped")
        return None
    keep = clin[clin[col].astype(str).isin(cfg["cohort"]["sex_keep"])][cfg["columns"]["patient"]]
    return set(keep)


def _rows_for_breast(clin_exam: pd.DataFrame, side: str, c: dict) -> pd.DataFrame:
    s = clin_exam[c["side"]]
    return clin_exam[(s == side) | (s == "B") | s.isna()]


def specimen_kind(value, cfg: dict) -> str:
    v = str(value).lower()
    ta = cfg["task_a"]
    if any(p in v for p in ta["needle_patterns"]):
        return "needle"
    if any(p in v for p in ta["surgical_patterns"]):
        return "surgical"
    return "other"


def findings_tokens(rows: pd.DataFrame, cfg: dict) -> list[str]:
    """Radiologist findings of one breast exam as `field=value` tokens (never pathology).

    Rows from procedure / treatment visits and listed clip / post-op codes are dropped, and only
    BI-RADS 0-5 assessments are kept, so BI-RADS 6 ("known biopsy-proven cancer") never enters."""
    c, fc = cfg["columns"], cfg["findings"]
    if fc.get("exclude_desc_regex") and c["desc"] in rows:
        rows = rows[~rows[c["desc"]].astype(str).str.contains(fc["exclude_desc_regex"], case=False, regex=True)]
    tokens = set()
    for f in fc["fields"]:
        if f not in rows:
            continue
        bad = {str(x) for x in fc.get("exclude_codes", {}).get(f, [])}
        for v in rows[f].dropna().astype(str).str.strip():
            if v and v.lower() != "nan" and v not in bad:
                tokens.add(f"{f}={v}")
    if fc.get("include_birads"):
        for b in rows[c["asses"]].map(asses_to_birads).dropna():
            if 0 <= b <= 5:
                tokens.add(f"birads={int(b)}")
    return sorted(tokens)


def _norm_side(x):
    s = str(x).strip().upper()
    return s if s in ("L", "R", "B") else None


def apply_saved_split(exams: pd.DataFrame, path) -> pd.DataFrame:
    """Reuse the original study's split: a csv/parquet with breast_exam_id (or exam + side columns),
    a split column (dev/test) and a fold column. Exams absent from the file are dropped."""
    from pathlib import Path as _P

    path = _P(path)
    s = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    cols = {c.lower(): c for c in s.columns}
    if "breast_exam_id" not in cols:
        ex = next(cols[k] for k in ("acc_anon", "exam", "accession") if k in cols)
        sd = next(cols[k] for k in ("side", "laterality", "imagelateralityfinal", "breast") if k in cols)
        s["breast_exam_id"] = s[ex].astype(str) + "_" + s[sd].astype(str).str.upper().str[0]
    else:
        s["breast_exam_id"] = s[cols["breast_exam_id"]].astype(str)
    split_col = next((cols[k] for k in ("split", "partition", "set", "subset") if k in cols), None)
    fold_col = next((cols[k] for k in ("fold", "cv_fold", "dev_fold") if k in cols), None)
    s = s.drop_duplicates("breast_exam_id").set_index("breast_exam_id")
    out = exams[exams.breast_exam_id.isin(s.index)].copy()
    out["split"] = s.loc[out.breast_exam_id, split_col].astype(str).str.lower().values if split_col else "dev"
    out["split"] = out["split"].replace({"train": "dev", "development": "dev", "holdout": "test", "val": "dev"})
    out["fold"] = s.loc[out.breast_exam_id, fold_col].fillna(-1).astype(int).values if fold_col else -1
    out.loc[out.split == "test", "fold"] = -1
    print(f"[cohort] saved split {path.name}: kept {len(out)} of {len(exams)} exams "
          f"({(out.split == 'dev').sum()} dev / {(out.split == 'test').sum()} test)")
    return out.reset_index(drop=True)


def assign_splits(exams: pd.DataFrame, cfg: dict, label_col: str = "label") -> pd.DataFrame:
    """Patient-level test hold-out, then patient-level K folds on dev (stratified by label)."""
    seed, k = cfg["seed"], cfg["n_folds"]
    exams = exams.reset_index(drop=True).copy()
    y, groups = exams[label_col].astype(int).values, exams["patient"].values
    n_test_splits = max(2, int(round(1.0 / cfg["test_frac"])))
    sgkf = StratifiedGroupKFold(n_splits=n_test_splits, shuffle=True, random_state=seed)
    _, test_idx = next(sgkf.split(exams, y, groups))
    exams["split"] = "dev"
    exams.loc[test_idx, "split"] = "test"
    exams["fold"] = -1
    dev = exams.index[exams.split == "dev"]
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for f, (_, val_idx) in enumerate(sgkf.split(dev, y[dev], groups[dev])):
        exams.loc[dev[val_idx], "fold"] = f
    return exams


def _cap_by_patient(exams: pd.DataFrame, cap, seed: int) -> pd.DataFrame:
    if cap is None or len(exams) <= cap:
        return exams
    rng = np.random.default_rng(seed)
    patients = exams["patient"].unique()
    rng.shuffle(patients)
    counts = exams.groupby("patient").size()
    keep, total = [], 0
    for p in patients:
        if total >= cap:
            break
        keep.append(p)
        total += counts[p]
    return exams[exams.patient.isin(keep)]


def _exam_info(clin: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per exam: patient, study date, exam type, age, demographics (female patients only)."""
    c = cfg["columns"]
    fem = female_patients(clin, cfg)
    if fem is not None:
        clin = clin[clin[c["patient"]].isin(fem)]
    g = clin.groupby(c["exam"], sort=False)
    info = pd.DataFrame({
        "patient": g[c["patient"]].first(),
        "study_date": pd.to_datetime(g[c["study_date"]].first(), errors="coerce"),
        "desc": g[c["desc"]].first(),
        "age": pd.to_numeric(g[c["age"]].first(), errors="coerce") if c["age"] in clin else np.nan,
        "race": g[c["race"]].first() if c["race"] in clin else "unknown",
        "ethnicity": g[c["ethnicity"]].first() if c["ethnicity"] in clin else "unknown",
    })
    info["exam_type"] = info["desc"].map(exam_type)
    info.index.name = "exam"
    return info.reset_index()


def _breast_exams_with_images(meta_sel: pd.DataFrame, c: dict) -> pd.DataFrame:
    m = meta_sel.copy()
    if c["manufacturer"] not in m:
        m[c["manufacturer"]] = "unknown"
    be = m.groupby([c["exam"], c["img_laterality"]]).agg(
        manufacturer=(c["manufacturer"], "first"),
        n_images=(c["dicom_path"], "size"),
    ).reset_index().rename(columns={c["exam"]: "exam", c["img_laterality"]: "side"})
    return be


def _images_for(exams: pd.DataFrame, meta_sel: pd.DataFrame, cfg: dict, task: str) -> pd.DataFrame:
    c = cfg["columns"]
    m = meta_sel.rename(columns={c["exam"]: "exam", c["img_laterality"]: "side", c["dicom_path"]: "dicom_path"})
    keep = ["breast_exam_id", "patient", "exam", "side", "label", "split", "fold"]
    imgs = m[["exam", "side", "dicom_path"]].merge(exams[keep], on=["exam", "side"], how="inner")
    imgs["png"] = [png_relpath(task, d, p, e) for d, p, e in zip(imgs.dicom_path, imgs.patient, imgs.exam)]
    imgs = imgs.drop_duplicates("png").reset_index(drop=True)
    return imgs


# --------------------------------------------------------------------------- Task A
def _pathology_records(clin: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Pathology rows with an effective laterality: the recorded pathology side (bside) takes
    precedence over the clinical finding side; bilateral / unsided records can match either breast."""
    c = cfg["columns"]
    cols = [c["patient"], c["proc_date"], c["bside"], c["side"], c["path_severity"]]
    has_type = c["specimen_type"] in clin
    if has_type:
        cols.append(c["specimen_type"])
    path = clin[cols].dropna(subset=[c["proc_date"], c["path_severity"]]).copy()
    path.columns = ["patient", "proc_date", "bside", "fside", "sev"] + (["type"] if has_type else [])
    if not has_type:
        path["type"] = np.nan
    path["proc_date"] = pd.to_datetime(path["proc_date"], errors="coerce")
    path["sev"] = pd.to_numeric(path["sev"], errors="coerce")
    path = path.dropna(subset=["proc_date", "sev"])
    path["sev"] = path["sev"].astype(int)
    eff = path.bside.map(_norm_side)
    path["path_side"] = eff.where(eff.notna(), path.fside.map(_norm_side))
    path["kind"] = path["type"].map(lambda v: specimen_kind(v, cfg))
    return path.drop(columns=["bside", "fside"]).drop_duplicates()


def label_from_severities(sevs, cfg: dict) -> float:
    ta = cfg["task_a"]
    s = set(int(x) for x in sevs)
    if s & set(ta["malignant_severity"]):
        return 1.0
    if s & set(ta["excluded_severity"]):
        return np.nan
    return 0.0


def build_task_a(clin: pd.DataFrame, meta: pd.DataFrame, cfg: dict):
    """Returns (images, exams, findings, pathology) for Task A."""
    c, ta = cfg["columns"], cfg["task_a"]
    lo, hi = ta["biopsy_window_days"]
    path = _pathology_records(clin, cfg)
    info = _exam_info(clin, cfg)
    meta_sel = select_images(meta, cfg)
    be = _breast_exams_with_images(meta_sel, c).merge(info, on="exam", how="inner")

    cand = be.merge(path, on="patient", how="inner")
    cand = cand[(cand.path_side == cand.side) | (cand.path_side == "B") | cand.path_side.isna()]
    cand = cand.assign(delta_days=(cand.proc_date - cand.study_date).dt.days)
    cand = cand[(cand.delta_days >= lo) & (cand.delta_days <= hi)]
    cand["breast_exam_id"] = cand.exam.astype(str) + "_" + cand.side

    labels = cand.groupby("breast_exam_id")["sev"].apply(lambda v: label_from_severities(v, cfg)).rename("label")
    kinds = cand.groupby("breast_exam_id")["kind"].apply(lambda k: "+".join(sorted(set(k)))).rename("specimen_kinds")
    be["breast_exam_id"] = be.exam.astype(str) + "_" + be.side
    exams = be.merge(labels, on="breast_exam_id").merge(kinds, on="breast_exam_id").dropna(subset=["label"])
    exams["label"] = exams.label.astype(int)
    exams = exams.reset_index(drop=True)

    saved = (cfg["paths"].get("saved_split") or {}).get("a")
    exams = apply_saved_split(exams, saved) if saved else assign_splits(exams, cfg)
    images = _images_for(exams, meta_sel, cfg, "a")
    exams = exams[exams.breast_exam_id.isin(images.breast_exam_id)].reset_index(drop=True)

    findings = _findings_table(clin, exams, cfg)
    pathology = cand[cand.breast_exam_id.isin(exams.breast_exam_id)][
        ["breast_exam_id", "patient", "sev", "type", "kind", "delta_days"]].reset_index(drop=True)
    print("[cohort] specimen types in the Task A window:\n" +
          pathology.groupby(["kind", "type"], dropna=False).size().sort_values(ascending=False).head(25).to_string())
    return images, exams, findings, pathology


def _findings_table(clin: pd.DataFrame, exams: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Long table (breast_exam_id, token) of findings matched on patient + index accession + laterality."""
    c = cfg["columns"]
    sub = clin[clin[c["exam"]].isin(exams.exam)]
    by_exam = dict(tuple(sub.groupby(c["exam"])))
    rows = []
    for bid, e, s in zip(exams.breast_exam_id, exams.exam, exams.side):
        r = by_exam.get(e)
        if r is None:
            continue
        for t in findings_tokens(_rows_for_breast(r, s, c), cfg):
            rows.append((bid, t))
    return pd.DataFrame(rows, columns=["breast_exam_id", "token"])


# --------------------------------------------------------------------------- Task B
def build_task_b(clin: pd.DataFrame, meta: pd.DataFrame, cfg: dict):
    c, tb = cfg["columns"], cfg["task_b"]
    info = _exam_info(clin, cfg)
    if tb.get("embed_fold") is not None:
        fold_of = info.patient.map(lambda p: embed_fold(p, tb["n_embed_folds"]))
        info = info[fold_of == tb["embed_fold"]]
    meta_sel = select_images(meta, cfg)
    be = _breast_exams_with_images(meta_sel, c).merge(info, on="exam", how="inner")

    clin_by_exam = dict(tuple(clin[clin[c["exam"]].isin(be.exam)].groupby(c["exam"])))
    labels = []
    for e, s in zip(be.exam, be.side):
        rows = _rows_for_breast(clin_by_exam.get(e, clin.iloc[:0]), s, c)
        b = rows[c["asses"]].map(asses_to_birads).dropna()
        b = [int(x) for x in b if int(x) in tb["classes"]]
        labels.append(max(b, key=BIRADS_SEVERITY.get) if b else np.nan)
    be["label"] = labels
    exams = be.dropna(subset=["label"]).reset_index(drop=True)
    exams["label"] = exams.label.astype(int)
    exams["breast_exam_id"] = exams.exam.astype(str) + "_" + exams.side
    saved = (cfg["paths"].get("saved_split") or {}).get("b")
    if saved:
        exams = apply_saved_split(exams, saved)
    else:
        exams = assign_splits(exams, cfg)
        seed = cfg["seed"]
        dev = _cap_by_patient(exams[exams.split == "dev"], tb.get("max_dev_exams"), seed)
        test = _cap_by_patient(exams[exams.split == "test"], tb.get("max_test_exams"), seed + 1)
        exams = pd.concat([dev, test]).reset_index(drop=True)
    images = _images_for(exams, meta_sel, cfg, "b")
    exams = exams[exams.breast_exam_id.isin(images.breast_exam_id)].reset_index(drop=True)
    return images, exams


def summarize(images: pd.DataFrame, exams: pd.DataFrame) -> dict:
    out = {"n_images": len(images), "n_breast_exams": len(exams), "n_patients": exams.patient.nunique()}
    for split in ["dev", "test"]:
        e = exams[exams.split == split]
        out[split] = {"exams": len(e), "patients": e.patient.nunique(),
                      "label_counts": {int(k): int(v) for k, v in e.label.value_counts().sort_index().items()}}
    return out
