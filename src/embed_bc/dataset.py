"""PyTorch dataset over the preprocessed PNGs."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .preprocess import mask_markers

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """ImageNet-style augmentation adapted to mammograms (laterality is already normalised,
    so no horizontal flip; vertical flip, small affine and intensity jitter)."""
    h, w = img.shape
    if rng.random() < 0.5:
        img = img[::-1]
    angle = rng.uniform(-10, 10)
    scale = rng.uniform(0.9, 1.1)
    tx, ty = rng.uniform(-0.05, 0.05) * w, rng.uniform(-0.05, 0.05) * h
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[:, 2] += (tx, ty)
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    img = img.astype(np.float32)
    img = img * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15)
    gamma = rng.uniform(0.85, 1.15)
    img = 255.0 * (np.clip(img, 0, 255) / 255.0) ** gamma
    return img


class MammoDataset(Dataset):
    def __init__(self, df: pd.DataFrame, png_root: str | Path, size_hw, n_classes: int,
                 train: bool = False, mask_markers: bool = False, seed: int = 0):
        self.df = df.reset_index(drop=True)
        self.root = Path(png_root)
        self.size = tuple(size_hw)
        self.n_classes = n_classes
        self.train = train
        self.mask = mask_markers
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.df)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def load(self, i: int) -> np.ndarray:
        path = self.root / self.df.png[i]
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        H, W = self.size
        if img.shape != (H, W):
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        if self.mask:
            img = mask_markers(img)
        return img

    def __getitem__(self, i: int):
        img = self.load(i)
        if self.train:
            rng = np.random.default_rng((self.seed, self.epoch, i))
            img = augment(img, rng)
        img = img.astype(np.float32) / 255.0
        x = np.repeat(img[None], 3, axis=0)
        x = (x - MEAN[:, None, None]) / STD[:, None, None]
        y = self.df.label[i]
        y = torch.tensor(float(y)) if self.n_classes == 1 else torch.tensor(int(y))
        return torch.from_numpy(np.ascontiguousarray(x)), y
