"""Small shared helpers."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def write_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=default)


def read_json(path: str | Path):
    with open(path) as f:
        return json.load(f)


def run_name(task: str, backbone: str, size) -> str:
    return f"{task}_{backbone}_{size[0]}x{size[1]}"


def out_dirs(cfg: dict) -> dict[str, Path]:
    root = Path(cfg["paths"]["out_dir"])
    dirs = {
        "root": root,
        "cohorts": root / "cohorts",
        "runs": root / "runs",
        "preds": root / "predictions",
        "metrics": root / "metrics",
        "figures": root / "figures",
        "private": root / "private",  # anything that contains EMBED pixels (never commit)
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs
