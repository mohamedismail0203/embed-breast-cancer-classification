"""Stage s0 (tables) and s2 (images) download from the EMBED open-data S3 bucket.

Access needs credentials issued by the HITI Lab after an approved application
(see docs/data_access.md). Credentials are read from the standard AWS environment
variables (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY) or ~/.aws/credentials;
they are never written to disk by this code.

Images are streamed: each DICOM is downloaded to a temporary file, converted to a
PNG at the task's storage size and deleted, so the raw ~20 MB DICOMs never pile up
on the Colab disk. Already converted PNGs are skipped, so the stage can be resumed.
"""
from __future__ import annotations

import os
import re
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import pandas as pd
from tqdm.auto import tqdm

from .preprocess import process_dicom


def s3_client(cfg: dict):
    import boto3

    return boto3.client("s3", region_name=cfg["s3"]["region"])


def download_tables(cfg: dict) -> list[Path]:
    s3, bucket = s3_client(cfg), cfg["s3"]["bucket"]
    out = Path(cfg["paths"]["tables_dir"])
    out.mkdir(parents=True, exist_ok=True)
    resp = s3.list_objects_v2(Bucket=bucket, Prefix=cfg["s3"]["tables_prefix"])
    files = []
    for obj in resp.get("Contents", []):
        key = obj["Key"]
        if key.endswith("/"):
            continue
        dst = out / Path(key).name
        if not dst.exists() or dst.stat().st_size != obj["Size"]:
            print(f"downloading s3://{bucket}/{key} ({obj['Size'] / 1e6:.1f} MB)")
            s3.download_file(bucket, key, str(dst))
        files.append(dst)
    return files


def dicom_key(dicom_path: str, cfg: dict) -> str:
    """Map `anon_dicom_path` from the metadata table to an S3 object key."""
    p = str(dicom_path).replace("\\", "/")
    strip = cfg["s3"].get("path_prefix_strip")
    if strip:
        return p[len(strip):].lstrip("/") if p.startswith(strip) else p.lstrip("/")
    m = re.search(r"(images/.*)$", p) or re.search(r"(cohort_?\d+/.*)$", p)
    if m:
        k = m.group(1)
        return k if k.startswith("images/") else f"images/{k}"
    return p.lstrip("/")


def check_key_mapping(images: pd.DataFrame, cfg: dict, n: int = 3) -> None:
    """Fail early with a clear message if the path -> key rule is wrong for this release."""
    s3, bucket = s3_client(cfg), cfg["s3"]["bucket"]
    for path in images.dicom_path.head(n):
        key = dicom_key(path, cfg)
        try:
            s3.head_object(Bucket=bucket, Key=key)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"Could not find s3://{bucket}/{key} (from {path}). Run `aws s3 ls s3://{bucket}/images/` "
                "and set s3.path_prefix_strip in the config so that anon_dicom_path maps to the key."
            ) from e


def _fetch_one(s3, bucket, key, dst: Path, size_hw, margin) -> str | None:
    if dst.exists():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".dcm")
    os.close(fd)
    try:
        s3.download_file(bucket, key, tmp)
        img = process_dicom(tmp, size_hw, margin)
        cv2.imwrite(str(dst), img)
        return None
    except Exception as e:  # noqa: BLE001
        return f"{key}: {e}"
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def download_images(images: pd.DataFrame, task: str, cfg: dict) -> list[str]:
    s3, bucket = s3_client(cfg), cfg["s3"]["bucket"]
    png_root = Path(cfg["paths"]["png_dir"])
    size_hw = tuple(cfg["images"]["store_size"][task])
    margin = cfg["images"]["crop_margin"]
    todo = [(dicom_key(d, cfg), png_root / p) for d, p in zip(images.dicom_path, images.png)
            if not (png_root / p).exists()]
    print(f"task {task}: {len(images) - len(todo)} PNGs present, {len(todo)} to download")
    errors = []
    with ThreadPoolExecutor(max_workers=cfg["s3"]["workers"]) as ex:
        futs = [ex.submit(_fetch_one, s3, bucket, k, d, size_hw, margin) for k, d in todo]
        for f in tqdm(as_completed(futs), total=len(futs), desc=f"s2 task {task}"):
            if (err := f.result()) is not None:
                errors.append(err)
    return errors


# ------------------------------------------------------------- PNG archives on Google Drive
def pack_pngs(cfg: dict, task: str) -> Path | None:
    arch_dir = cfg["paths"].get("png_archive_dir")
    if not arch_dir:
        return None
    src = Path(cfg["paths"]["png_dir"]) / task
    dst = Path(arch_dir) / f"png_{task}.tar"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tar.part")
    with tarfile.open(tmp, "w") as tar:
        tar.add(src, arcname=task)
    tmp.replace(dst)
    return dst


def unpack_pngs(cfg: dict, task: str) -> bool:
    arch_dir = cfg["paths"].get("png_archive_dir")
    if not arch_dir:
        return False
    arch = Path(arch_dir) / f"png_{task}.tar"
    root = Path(cfg["paths"]["png_dir"])
    if not arch.exists() or (root / task).exists():
        return (root / task).exists()
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(arch) as tar:
        tar.extractall(root, filter="data")
    return True
