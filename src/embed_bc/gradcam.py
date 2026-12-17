"""Grad-CAM for a trained image model. Output contains EMBED pixels, so it goes to
outputs/private/ (git-ignored) and must not be published (EMBED data use agreement)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from .dataset import MammoDataset
from .models import build_model, gradcam_layer
from .utils import out_dirs, run_name


def gradcam(model, layer, x: torch.Tensor) -> np.ndarray:
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.zero_grad()
    out = model(x)
    out[:, 0].sum().backward()
    h1.remove(); h2.remove()
    a, g = acts["a"], grads["g"]
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * a).sum(1)).detach().cpu().numpy()
    return np.stack([c / (c.max() + 1e-8) for c in cam])


def run_gradcam(cfg: dict, backbone: str, size, fold: int = 0, n: int = 8, log=print) -> Path:
    d = out_dirs(cfg)
    name = run_name("a", backbone, size)
    images = pd.read_csv(d["cohorts"] / "a_images.csv")
    test = images[images.split == "test"].sort_values("label", ascending=False).head(n)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(backbone, 1, pretrained=False).to(device)
    model.load_state_dict(torch.load(d["runs"] / name / f"fold{fold}" / "best.pt", map_location=device))
    model.eval()
    ds = MammoDataset(test, cfg["paths"]["png_dir"], size, 1)
    out = d["private"] / "gradcam" / name
    out.mkdir(parents=True, exist_ok=True)
    layer = gradcam_layer(model, backbone)
    for i in range(len(ds)):
        x, _ = ds[i]
        cam = gradcam(model, layer, x[None].to(device).requires_grad_(True))[0]
        img = ds.load(i)
        heat = cv2.applyColorMap((cv2.resize(cam, img.shape[::-1]) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        over = cv2.addWeighted(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), 0.6, heat, 0.4, 0)
        cv2.imwrite(str(out / f"{i:02d}_label{int(test.label.iloc[i])}.png"), over)
    log(f"Grad-CAM overlays written to {out} (private, do not publish)")
    return out
