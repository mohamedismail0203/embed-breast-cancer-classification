# Method notes: how this repo maps to the report and the manuscript

Two documents describe the work:
* **Report (PDF)**, *Deep Learning for Breast Cancer Classification on the EMBED Mammography Dataset: A Multi-Model Study*. It covers the image models for Task A and Task B, stacking, test-set results and the marker test. Stages `s2`–`s7`.
* **Manuscript v2**, *EMBED Task A research manuscript*. It is a structured-findings study on the Task A development cohort with logistic regression only and no images. Stage `f1`, notebook `04_findings_study.ipynb`.

## Task A cohort (shared by both)
| Rule | Implementation |
|---|---|
| Unit = one breast at one accession | `breast_exam_id = <acc_anon>_<L/R>` |
| Patients recorded as female | `columns.sex` (`GENDER_DESC`) in `cohort.sex_keep`; skipped with a warning if the column is absent |
| CC / MLO, no spot compression / magnification | `images.views`, `images.exclude_spot_mag` |
| One image per breast × accession × view, native 2D preferred | `images.image_types: [2D, C-view]`, `images.prefer_image_type: 2D` |
| Pathology 1–180 days after `study_date_anon` (inclusive) | `task_a.biopsy_window_days` |
| Pathology laterality (`bside`) takes precedence over finding side; bilateral matches either breast | `cohort._pathology_records` |
| Needle and surgical specimens | all specimens; kind from `type` via `task_a.needle_patterns` / `surgical_patterns` |
| Severity 0/1 → malignant; else 2/3/5 → excluded; else benign | `task_a.malignant_severity`, `excluded_severity` |

Severity 5 means "non-breast malignancy" in this release's local legend (the manuscript found 80 such rows, all non-breast cancers, and no severity-6 rows). The public GitHub dictionary defines 5 differently. The exclusion rule is the same either way.

Sizes to expect: 1,757 breast exams from 1,513 patients. The development set has 1,409 exams from 1,210 patients (457 malignant). The historical holdout has 348 exams from 303 patients.

## Findings predictors (manuscript)
* **Basic**: age centred at 60 and divided by 12 (missing → 60), plus binary exam type ("screen" in the description → screening, otherwise diagnostic).
* **Full**: basic plus indicators for mass shape, margin and density, calcification finding and distribution, other findings, and BI-RADS 0–5. Findings are matched on patient + index accession + laterality (unsided and bilateral findings go to both breasts).
* Removed:
  * rows from procedure / treatment visits (`findings.exclude_desc_regex`)
  * clip / post-op codes (`findings.exclude_codes`, which you fill from the clinical legend)
  * BI-RADS outside 0–5. **BI-RADS 6 is never a predictor.**
* **Vocabulary**: categories present in ≥ 10 breast exams **of the training fold**, applied to that fold's held-out exams.
* **Model**: logistic regression with C = 1 and max_iter = 2,000. Pooled out-of-fold AUC, AP and Brier. 2,000 patient-cluster bootstrap draws with seed 42, shared by all models (paired), omitting one-class draws.
* **Sensitivity analyses**: a needle-only label refit, and specimen strata (needle only / needle + surgical / surgical only) scored with the fixed primary predictions.

## Things to check against your table release
The original project scripts weren't available when this repo was written, so these settings were reconstructed from the manuscript text:
1. `findings.fields`: the exact name of the "other findings" column (default `otherfind`; absent columns are skipped).
2. `findings.exclude_desc_regex` and `findings.exclude_codes`: which visits and finding codes count as procedure, clip or post-op.
3. `task_a.needle_patterns` / `surgical_patterns`: how `type` values map to needle vs surgical. Stage `s1` prints every `type` value with its assigned kind.

## Matching the manuscript exactly
The manuscript uses the team's **saved** development partition. Set `paths.saved_split.a` to that file (e.g. `outputs/cohort/metadata_images.parquet` or `outputs_v2/clinical_baseline_dev/a_dev_clinical_baseline_oof.parquet`). It needs breast-exam ids (or accession + side), a split column and a fold column. With a fresh split, expect AUCs to differ by roughly ±0.02.

## Validation-fold reuse in the image models
The report picked each image model's best epoch on the validation fold that also produced its out-of-fold scores. The manuscript lists this as a limitation. `train.select_on: val` reproduces the report. `train.select_on: last` trains for a fixed schedule and keeps the last weights, which avoids the reuse.
