"""Fast unit tests (no GPU, no EMBED access). Run: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embed_bc import cohort, metrics, preprocess  # noqa: E402
from embed_bc.config import load_config  # noqa: E402
from embed_bc.download import _fetch_one, dicom_key  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def make_dicom(path, arr, photometric="MONOCHROME2"):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.PixelData = arr.astype(np.uint16).tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def fake_breast(h=400, w=300, right=False):
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w), np.uint16)
    breast = ((xx / (0.7 * w)) ** 2 + ((yy - h / 2) / (0.4 * h)) ** 2) < 1
    img[breast] = 3000
    return img[:, ::-1] if right else img


def test_config_inheritance():
    cfg = load_config(ROOT / "configs" / "colab_lite.yaml", ["train.epochs=3"])
    assert cfg["task_b"]["enabled"] is False
    assert cfg["train"]["epochs"] == 3
    assert cfg["columns"]["patient"] == "empi_anon"  # inherited from base


@pytest.mark.parametrize("right", [False, True])
def test_dicom_to_png(tmp_path, right):
    p = tmp_path / "x.dcm"
    make_dicom(p, fake_breast(right=right))
    out = preprocess.process_dicom(str(p), (128, 96))
    assert out.shape == (128, 96) and out.dtype == np.uint8
    assert out[:, :20].mean() > out[:, -20:].mean()  # breast moved to the left


def test_monochrome1_inverted(tmp_path):
    p = tmp_path / "x.dcm"
    make_dicom(p, 4095 - fake_breast(), "MONOCHROME1")
    import pydicom
    img = preprocess.dicom_to_uint8(pydicom.dcmread(p))
    assert img[200, 50] > img[5, 290]  # tissue bright, background dark


def test_crop_keeps_tissue():
    img = (fake_breast() // 12).astype(np.uint8)
    crop = preprocess.crop_breast(img)
    assert crop.sum() == img.sum()  # nothing of the breast was cut away


def test_dicom_key():
    cfg = load_config(ROOT / "configs" / "base.yaml")
    assert dicom_key("/mnt/NAS2/data/cohort_1/123/456/a.dcm", cfg) == "images/cohort_1/123/456/a.dcm"
    cfg["s3"]["path_prefix_strip"] = "/mnt/NAS2/data/"
    assert dicom_key("/mnt/NAS2/data/cohort_1/123/456/a.dcm", cfg) == "cohort_1/123/456/a.dcm"


def test_fetch_one_streams_and_cleans(tmp_path):
    src = tmp_path / "src.dcm"
    make_dicom(src, fake_breast())

    class FakeS3:
        def download_file(self, bucket, key, dst):
            Path(dst).write_bytes(src.read_bytes())

    dst = tmp_path / "png" / "a.png"
    assert _fetch_one(FakeS3(), "b", "k", dst, (64, 48), 0.02) is None
    assert dst.exists()


def test_task_a_labels():
    cfg = load_config(ROOT / "configs" / "base.yaml")
    cfg["n_folds"], cfg["test_frac"] = 2, 0.5
    clin, meta = [], []
    # severities: 0 -> malignant, 4 -> benign, 2 -> excluded, 4 but 400 days later -> not in cohort
    for i, (sev, days) in enumerate([(0, 30), (4, 30), (2, 30), (4, 400), (1, 10), (4, 90), (0, 100), (4, 5)]):
        pid, acc = 100 + i, 500 + i
        clin.append({"empi_anon": pid, "acc_anon": acc, "study_date_anon": "2018-01-01", "desc": "MG Diagnostic",
                     "side": "L", "asses": "S", "age_at_study": 60, "bside": "L", "path_severity": sev,
                     "procdate_anon": str((pd.Timestamp("2018-01-01") + pd.Timedelta(days=days)).date()),
                     "massshape": "O", "massmargin": np.nan, "massdens": np.nan, "calcfind": np.nan,
                     "calcdistri": np.nan, "tissueden": 2, "RACE_DESC": "x", "ETHNIC_GROUP_DESC": "y"})
        for v in ["CC", "MLO"]:
            meta.append({"empi_anon": pid, "acc_anon": acc, "anon_dicom_path": f"/cohort_1/{pid}/{acc}/L{v}.dcm",
                         "ImageLateralityFinal": "L", "FinalImageType": "2D", "ViewPosition": v, "spot_mag": 0,
                         "Manufacturer": "HOLOGIC"})
    images, exams, findings, pathology = cohort.build_task_a(pd.DataFrame(clin), pd.DataFrame(meta), cfg)
    lab = dict(zip(exams.patient, exams.label))
    assert lab == {100: 1, 101: 0, 104: 1, 105: 0, 106: 1, 107: 0}
    assert len(images) == 12
    assert not set(exams[exams.split == "dev"].patient) & set(exams[exams.split == "test"].patient)


def test_worst_birads():
    assert max([1, 0, 2], key=cohort.BIRADS_SEVERITY.get) == 0
    assert max([0, 4], key=cohort.BIRADS_SEVERITY.get) == 4
    assert cohort.asses_to_birads("M") == 5 and np.isnan(cohort.asses_to_birads(None))


def test_metrics_and_bootstrap():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"patient": np.repeat(np.arange(50), 2), "label": rng.integers(0, 2, 100)})
    df["prob"] = np.clip(df.label * 0.6 + rng.random(100) * 0.5, 0, 1)
    auc = metrics.patient_bootstrap(df, lambda d: {"auc": metrics.safe_auc(d.label, d.prob)}, n=100)["auc"]
    assert auc[1] <= auc[0] <= auc[2]
    thr = metrics.choose_thresholds(df.label, df.prob)
    assert metrics.binary_at(df.label, df.prob, thr["sens_0.90"])["sensitivity"] >= 0.9
    cc = metrics.confidence_coverage(df.label, df.prob, 0.9)
    assert 0 <= cc["coverage"] <= 1


def test_findings_tokens_drop_birads6_and_procedure_visits():
    cfg = load_config(ROOT / "configs" / "base.yaml")
    rows = pd.DataFrame({"desc": ["MG Diagnostic", "MG Diagnostic", "US Biopsy procedure"],
                         "asses": ["S", "K", "M"], "massshape": ["O", np.nan, "R"], "calcfind": [np.nan, "P", "A"]})
    t = cohort.findings_tokens(rows, cfg)
    assert t == ["birads=4", "calcfind=P", "massshape=O"]  # no birads=6, nothing from the procedure row


def test_fold_local_vocabulary():
    from embed_bc.findings import vocabulary
    f = pd.DataFrame({"breast_exam_id": [f"e{i}" for i in range(12)] + ["x"],
                      "token": ["massshape=O"] * 12 + ["calcfind=P"]})
    assert vocabulary(f, [f"e{i}" for i in range(12)], "full", 10) == ["massshape=O"]
    assert vocabulary(f, [f"e{i}" for i in range(9)], "full", 10) == []


def test_one_image_per_view_prefers_2d():
    cfg = load_config(ROOT / "configs" / "base.yaml")
    meta = pd.DataFrame({"acc_anon": [1, 1, 1, 1], "ImageLateralityFinal": ["L"] * 4,
                         "FinalImageType": ["C-view", "2D", "C-view", "2D"], "ViewPosition": ["CC", "CC", "MLO", "XCCL"],
                         "spot_mag": [0, 0, 0, 0], "anon_dicom_path": ["a", "b", "c", "d"]})
    sel = cohort.select_images(meta, cfg)
    assert sorted(sel.anon_dicom_path) == ["b", "c"]  # 2D CC kept over C-view CC; C-view MLO as fallback


def test_exam_type_binary():
    assert cohort.exam_type("MG Screening Bilateral") == "screening"
    assert cohort.exam_type("MG Diagnostic Left") == "diagnostic"
    assert cohort.exam_type("MG Tomo Other") == "diagnostic"


def test_pathology_side_precedence():
    cfg = load_config(ROOT / "configs" / "base.yaml")
    clin = pd.DataFrame({"empi_anon": [1, 1], "procdate_anon": ["2020-01-01", "2020-01-02"], "bside": ["R", np.nan],
                         "side": ["L", "L"], "path_severity": [0, 4], "type": ["Core needle biopsy", "Lumpectomy"]})
    p = cohort._pathology_records(clin, cfg)
    assert list(p.path_side) == ["R", "L"] and list(p.kind) == ["needle", "surgical"]
