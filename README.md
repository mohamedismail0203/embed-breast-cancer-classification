# Breast Cancer Classification on EMBED: a multi-model deep learning study

Deep learning pipeline for mammogram classification on the **EMory BrEast imaging Dataset (EMBED)**, built to reproduce our group study end to end in Google Colab.

* **Task A: malignant vs benign** on breast exams performed 1–180 days before a biopsy.
* **Task B: BI-RADS category (0–5)**, the worst assessment per breast exam.
* **Task A structured-findings study (manuscript v2)**: how much the radiologist's recorded findings add to age and exam type, using logistic regression on the development cohort. It needs no images or GPU.

Three ImageNet-pretrained backbones (**ResNet-50, EfficientNetV2-S, ConvNeXt-Tiny**) are trained at two resolutions with 5-fold patient-level cross-validation. Their out-of-fold probabilities are stacked with a logistic regression together with clinical features (exam type, age) and, for Task A, the radiologist's pre-biopsy findings. All metrics are computed at the breast-exam level with patient-level bootstrap 95% CIs.

## Results reported in the study

**Task A structured-findings study (manuscript v2), pooled out-of-fold on 1,409 development breast exams (457 malignant)**

| Model | AUC (95% CI) | Paired difference vs basic (95% CI) |
|---|---|---|
| Age and examination type (basic) | 0.680 (0.648–0.710) | reference |
| + full findings | **0.795** (0.767–0.821) | +0.115 (+0.087 to +0.143) |
| + BI-RADS only (exploratory) | 0.745 (0.714–0.774) | +0.065 (+0.046 to +0.085) |
| + descriptors without BI-RADS (exploratory) | 0.773 (0.744–0.799) | +0.093 (+0.067 to +0.120) |

Average precision rose from 0.478 to 0.704 and Brier score fell from 0.201 to 0.160. The full model beat BI-RADS only by +0.050 (0.030–0.070). In a needle-biopsy-only refit (1,326 exams), the gain was +0.101 (0.074–0.128).

**Task A, test set (348 breast exams, 112 cancers), 6-model stack, thresholds frozen on dev**

| Inputs | AUC-ROC (95% CI) | Accuracy | Sensitivity | Specificity | PPV | NPV |
|---|---|---|---|---|---|---|
| Images only | 0.776 (0.725–0.826) | 73.3% | 25.9% | 95.8% | 74.4% | 73.1% |
| + exam type, age | 0.799 (0.750–0.848) | 73.6% | 40.2% | 89.4% | 64.3% | 75.9% |
| + radiologist findings | **0.826** (0.779–0.872) | 78.7% | 57.1% | 89.0% | 71.1% | 81.4% |

**Task B, test set (2,254 breast exams)**

| Inputs | Accuracy | Balanced accuracy | Macro AUC |
|---|---|---|---|
| Images only (stack of 3) | 43.6% | 39.1% | 0.781 |
| + exam type, age | 54.7% | 47.8% | 0.860 |

Key findings:
* Stacking and the non-image inputs drive the gains. Doubling resolution (768×512 → 1536×1024) added at most about 0.004 AUC.
* BI-RADS "image skill" is largely an **exam-type shortcut**: exam type alone reaches 42.8% dev accuracy, versus 42.7% for the image stack.
* **Marker-reliance test**: inpainting burned-in markers changed Task A dev AUC by −0.009 (95% CI −0.037 to +0.017), so there's no visible reliance on markers.
* This is **not** a screening model. Every Task A exam led to a biopsy, the data comes from a single institution, and there is no external validation.

The original run outputs (metrics, figures and saved splits) are kept in the team's original project folder with the team leader and are not included in this repository. After you run the pipeline, `scripts/compare_with_paper.py` prints your reproduced numbers next to these.

## Repository layout

```
configs/            base.yaml (all settings), colab_full.yaml, colab_lite.yaml, debug.yaml, paper_reference.json
src/embed_bc/
  cohort.py         Task A / Task B cohort definitions, labels, patient-level splits
  download.py       S3 download of tables and DICOMs (streamed, resumable), PNG archives on Drive
  preprocess.py     DICOM → VOI LUT → laterality flip → breast crop (v2 fix) → resize; marker inpainting
  dataset.py        PyTorch dataset + mammography augmentations
  models.py         timm backbones, Grad-CAM target layers
  train.py          K-fold training with AMP, early stopping, resumable checkpoints
  stacking.py       logistic stacker over image models + clinical / reading features
  metrics.py        exam-level aggregation, thresholds, ECE, coverage, patient bootstrap
  evaluate.py       every number in the report → outputs/metrics/*.json, final_summary.csv
  findings.py       structured-findings features with fold-local vocabularies
  findings_baseline.py  manuscript analysis: Table 1, needle-only refit, specimen strata
  plots.py          ROC/PR, confusion, calibration, coverage, ablation, training curves
  gradcam.py        Grad-CAM overlays (private output)
scripts/
  run_pipeline.py   stages s0–s7 (see below)
  make_synthetic.py fake EMBED-shaped data for testing without access
  compare_with_paper.py
notebooks/          Colab notebooks 00–04 + demo on synthetic data
tests/              unit tests (pytest)
docs/               data access guide, method notes
```

## Pipeline stages

| Stage | What it does | Colab T4 time (approx.) |
|---|---|---|
| s0 | download EMBED tables | 1 min |
| s1 | build cohorts + patient-level splits | 2 min |
| f1 | Task A structured-findings study (manuscript), tables only | 2–5 min (CPU) |
| s2 | download DICOMs → cropped PNGs (Task A / Task B) | ~1 h / 4–6 h |
| s3 | train image models, 5 folds each | Task A: ~5 h (768×512) + ~18 h (1536×1024); Task B: 8–12 h |
| s4 | Grad-CAM overlays (private) | 5 min |
| s5 | stacking + evaluation + bootstrap CIs | 10–20 min (CPU) |
| s6 | marker-reliance test summary | 1 min (+ one extra training run) |
| s7 | figures + `final_summary.csv` | 1 min |

The full run is **about 35–45 GPU-hours on a T4, or about 12–15 h on an A100**. Colab Pro (100 compute units) covers a full T4 run. `configs/colab_lite.yaml` (Task A, 768×512 only, about 6 h) fits the free tier across a few sessions. These times are estimates, not measurements.

## How to run

### 1. Get data access
EMBED Open Data is free for non-commercial research but **controlled access**. Apply through the HITI Lab portal and you'll receive AWS keys valid for 90 days. Step-by-step: [`docs/data_access.md`](docs/data_access.md).

### 2. Run in Google Colab
1. Push this repo to your GitHub and edit `REPO_URL` in the first cell of each notebook.
2. Add `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` to Colab **Secrets** (🔑 icon). Never put them in a cell.
3. Run the notebooks in order:
   * `notebooks/00_setup_and_data.ipynb`: s0–s2
   * `notebooks/01_train_task_a.ipynb`: s3 Task A (+ optional marker test)
   * `notebooks/02_train_task_b.ipynb`: s3 Task B
   * `notebooks/03_evaluate_and_figures.ipynb`: s5–s7, comparison with the paper
   * `notebooks/04_findings_study.ipynb`: the manuscript's findings-only analysis (CPU, after s0–s1)

Everything is written to `MyDrive/embed_bc/` and every stage resumes where it stopped, so a Colab disconnect only costs the current epoch.

### 3. Or from the command line
```bash
pip install -r requirements.txt
python scripts/run_pipeline.py --config configs/colab_full.yaml --stages s0 s1 s2
python scripts/run_pipeline.py --config configs/colab_full.yaml --stages s3 --task a --run 0 1 2
python scripts/run_pipeline.py --config configs/colab_full.yaml --stages s5 s6 s7
# any setting can be overridden:  --set train.epochs=10 paths.out_dir=/tmp/out
```

### Try it without data
```bash
python scripts/make_synthetic.py --out data_synth
python scripts/run_pipeline.py --config configs/debug.yaml --stages s1 s3 s5 s7   # ~2 min on CPU
pytest -q
```

## Matching the manuscript exactly

The code follows the manuscript's cohort and modelling rules (see [`docs/methods_notes.md`](docs/methods_notes.md)). To get the **same numbers**, you also need the team's **saved development split**, because a freshly drawn split changes AUCs by about ±0.02:

```bash
python scripts/run_pipeline.py --config configs/colab_full.yaml --stages s1 f1 --task a \
    --set paths.saved_split.a=/content/drive/MyDrive/embed_bc/saved/a_dev_clinical_baseline_oof.parquet
pip install -r requirements-manuscript.txt   # the manuscript's exact pandas / NumPy / scikit-learn versions
```

## Method details

* **Task A labels** from `path_severity` of biopsies on the same breast 1–180 days after the exam: malignant if any lesion is 0/1 (invasive / in situ); excluded if 2, 3 or 5; benign otherwise.
* **Task B labels**: worst `asses` on the breast exam (severity order 1 < 2 < 3 < 0 < 4 < 5); exams with BI-RADS 6 (known cancer) are excluded. Only EMBED fold 0 of 5 is used (patients hashed into folds), capped to the study's dev/test sizes.
* **Cohort** (manuscript rules): patients recorded as female; one image per breast × accession × view, with native 2D preferred and C-view as fallback; pathology laterality takes precedence over finding laterality; binary exam type.
* **Radiologist findings** (Task A "+ findings" stack and the manuscript study): indicators with a fold-local vocabulary (≥ 10 training exams). Procedure visits and clip / post-op codes are removed, and **BI-RADS 6 is never a predictor**.
* **Images**: CC/MLO views (no spot/magnification). VOI LUT → 8-bit, flipped so the breast is on the left, cropped to the largest breast component plus margin, then resized with padding.
* **Splits**: patient-level 80/20 dev/test hold-out, then 5 patient-level folds on dev (`StratifiedGroupKFold`). The test set is touched once, in s5.
* **Checkpoint choice**: `train.select_on: val` (default, as in the report) keeps the best epoch on the validation fold. `last` keeps the final epoch so the validation fold isn't reused.
* **Training**: AdamW, cosine LR with warm-up, mixed precision, gradient accumulation, early stopping on validation exam-level AUC (Task A) or macro AUC (Task B). BCE for Task A, cross-entropy for Task B.
* **Stacking**: logistic regression on image-model logits (+ features). Dev predictions are out-of-fold over the same folds; test predictions come from a refit on all dev data. Test image-model scores are the mean of the 5 fold models.
* **Thresholds** (0.5, Youden's J, max-accuracy, sensitivity ≥ 0.90) are chosen on dev and frozen.
* **CIs**: 2,000 patient-level bootstrap resamples (all exams of a patient move together).

## Data use and privacy

EMBED is distributed under a data use agreement. **This repository contains no EMBED images, DICOMs, PNGs, patient-level tables, predictions or checkpoints**, and `.gitignore` blocks them. Only code, configs, aggregate metrics and plots without images are meant to be committed. Grad-CAM overlays go to `outputs/private/` and must not be published.

## Authors

Imad Lembachar, Meriem Boudira, Mohammed Ismail Touati, Ghizlane Ben Mhamed. Supervisor: Professor Li Ping.

## Citation

If you use EMBED, cite: Jeong JJ, Vey BL, Bhimireddy A, et al. *The EMory BrEast imaging Dataset (EMBED): A Racially Diverse, Granular Dataset of 3.4 Million Screening and Diagnostic Mammographic Images.* Radiology: Artificial Intelligence, 2023. https://doi.org/10.1148/ryai.220047

## Troubleshooting

* **`Could not find s3://embed-dataset-open/...`**: the path rule from `anon_dicom_path` to the S3 key differs in your table release. Run `aws s3 ls s3://embed-dataset-open/images/` and set `--set s3.path_prefix_strip=<prefix to remove>`.
* **Table file names differ**: set `s3.clinical_file` / `s3.metadata_file` (e.g. the non-`_reduced` versions).
* **CUDA out of memory at 1536×1024**: lower `train.batch_size` and raise `train.grad_accum` (keep the product at 16).
* **DICOM decode errors**: make sure `pylibjpeg-openjpeg` is installed (JPEG 2000 compressed files).
