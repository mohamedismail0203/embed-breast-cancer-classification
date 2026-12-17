"""DICOM -> cropped, laterality-normalised, resized 8-bit PNG.

The crop is the "v2 fixed crop" from the report: the breast is found as the largest
connected component of an Otsu mask computed on a *downsampled, blurred* image, and the
bounding box is padded by a margin. The first version thresholded the full-resolution
image directly, which could split the breast at thin skin-line regions and slice through
tissue (4 of 40 sampled images in the original run). Using the largest component's box
plus margin keeps all tissue.
"""
from __future__ import annotations

import cv2
import numpy as np


def dicom_to_uint8(ds) -> np.ndarray:
    """Read pixel data, apply the VOI LUT / window, fix MONOCHROME1 and scale to uint8."""
    try:
        from pydicom.pixels import apply_voi_lut  # pydicom >= 3
    except ImportError:  # pydicom 2.x
        from pydicom.pixel_data_handlers.util import apply_voi_lut

    arr = ds.pixel_array
    try:
        arr = apply_voi_lut(arr, ds)
    except Exception:  # noqa: BLE001 - some files have broken VOI LUT tags
        pass
    arr = arr.astype(np.float32)
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = arr.max() - arr
    lo, hi = np.percentile(arr, [0.5, 99.5])
    arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
    return (arr * 255).astype(np.uint8)


def breast_on_left(img: np.ndarray) -> np.ndarray:
    """Flip horizontally so the chest wall is always on the left side of the image."""
    h, w = img.shape
    left, right = img[:, : w // 2].mean(), img[:, w // 2 :].mean()
    return img if left >= right else img[:, ::-1]


def crop_breast(img: np.ndarray, margin: float = 0.02) -> np.ndarray:
    h, w = img.shape
    scale = 512.0 / max(h, w)
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    _, mask = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return img
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh = stats[i, :4]
    x0, y0 = int(x / scale), int(y / scale)
    x1, y1 = int((x + bw) / scale), int((y + bh) / scale)
    mx, my = int(margin * w), int(margin * h)
    x0, y0, x1, y1 = max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)
    # never crop away the chest wall side: keep from column 0 (breast is on the left)
    return img[y0:y1, 0:x1]


def resize_pad(img: np.ndarray, size_hw) -> np.ndarray:
    """Resize keeping aspect ratio, pad with zeros on the right/bottom to (H, W)."""
    H, W = size_hw
    h, w = img.shape
    s = min(H / h, W / w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    out = np.zeros((H, W), np.uint8)
    out[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def process_array(img: np.ndarray, size_hw, margin: float = 0.02) -> np.ndarray:
    img = breast_on_left(img)
    img = crop_breast(img, margin)
    return resize_pad(np.ascontiguousarray(img), size_hw)


def process_dicom(path: str, size_hw, margin: float = 0.02) -> np.ndarray:
    import pydicom

    ds = pydicom.dcmread(path)
    return process_array(dicom_to_uint8(ds), size_hw, margin)


# ----------------------------------------------------------------- marker test (report section 4.3)
def mask_markers(img: np.ndarray, thresh: int = 250, max_area_frac: float = 0.002) -> np.ndarray:
    """Detect small saturated overlays (rings, chips, BBs, text) and inpaint them.

    Simple by design, like the original experiment: near-white connected components
    that are small relative to the image are treated as markers.
    """
    _, m = cv2.threshold(img, thresh, 255, cv2.THRESH_BINARY)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    max_area = max_area_frac * img.size
    mask = np.zeros_like(img)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] <= max_area:
            mask[lab == i] = 255
    if not mask.any():
        return img
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    return cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
