"""Stage s3: patient-level K-fold training of one image model (task x backbone x resolution).

For every fold the model is trained on the other K-1 dev folds and validated on the held-out
fold. Outputs, under outputs/runs/<run>/ :
    fold{k}/best.pt        weights with the best validation metric (train.select_on=val, as in the study)
                           or the last epoch's weights (train.select_on=last, no validation reuse)
    fold{k}/last.pt        full training state, used to resume after a Colab disconnect
    fold{k}/history.csv    per-epoch train/val loss and metric
    fold{k}/val_pred.csv   out-of-fold image-level predictions (from best.pt)
    fold{k}/test_pred.csv  test image-level predictions (from best.pt)
    fold{k}/DONE
and, once all folds are done, outputs/predictions/<run>_{oof,test}.csv where the test
prediction is the mean of the K fold models.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import MammoDataset
from .metrics import exam_level, task_metric
from .models import build_model
from .utils import out_dirs, run_name, seed_everything


def prob_columns(n_classes: int) -> list[str]:
    return ["prob"] if n_classes == 1 else [f"p{c}" for c in range(n_classes)]


@torch.no_grad()
def predict(model, loader, device, n_classes: int, amp: bool) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = model(x).float()
        p = torch.sigmoid(logits[:, 0]) if n_classes == 1 else torch.softmax(logits, 1)
        out.append(p.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0,) if n_classes == 1 else (0, n_classes))


def _with_preds(df: pd.DataFrame, p: np.ndarray, n_classes: int) -> pd.DataFrame:
    df = df.copy()
    if n_classes == 1:
        df["prob"] = p
    else:
        for c in range(n_classes):
            df[f"p{c}"] = p[:, c]
    return df


def train_fold(cfg, task, backbone, size, fold, images, n_classes, device, run_dir: Path, log=print):
    fdir = run_dir / f"fold{fold}"
    fdir.mkdir(parents=True, exist_ok=True)
    if (fdir / "DONE").exists():
        log(f"  fold {fold}: already done, skipping")
        return
    tc = cfg["train"]
    seed_everything(cfg["seed"] + fold)
    dev = images[images.split == "dev"]
    tr, va, te = dev[dev.fold != fold], dev[dev.fold == fold], images[images.split == "test"]
    root = cfg["paths"]["png_dir"]
    mk = dict(png_root=root, size_hw=size, n_classes=n_classes, mask_markers=tc.get("mask_markers", False))
    ds_tr = MammoDataset(tr, train=True, seed=cfg["seed"] + fold, **mk)
    dl_kw = dict(num_workers=tc["num_workers"], pin_memory=device.type == "cuda",
                 persistent_workers=tc["num_workers"] > 0)
    dl_tr = DataLoader(ds_tr, batch_size=tc["batch_size"], shuffle=True, drop_last=len(tr) > tc["batch_size"], **dl_kw)
    dl_va = DataLoader(MammoDataset(va, **mk), batch_size=tc["batch_size"] * 2, **dl_kw)
    dl_te = DataLoader(MammoDataset(te, **mk), batch_size=tc["batch_size"] * 2, **dl_kw)

    model = build_model(backbone, n_classes, tc["pretrained"]).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    steps_per_epoch = max(1, math.ceil(len(dl_tr) / tc["grad_accum"]))
    total, warm = tc["epochs"] * steps_per_epoch, tc["warmup_epochs"] * steps_per_epoch

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / max(1, warm)
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    amp = tc["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if n_classes == 1:
        crit = nn.BCEWithLogitsLoss()
    else:
        crit = nn.CrossEntropyLoss(label_smoothing=tc.get("label_smoothing", 0.0))

    start, best, bad, history = 0, -np.inf, 0, []
    if (fdir / "last.pt").exists():
        st = torch.load(fdir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start, best, bad, history = st["epoch"] + 1, st["best"], st["bad"], st["history"]
        log(f"  fold {fold}: resuming from epoch {start}")

    select_last = tc.get("select_on", "val") == "last"
    for epoch in range(start, tc["epochs"]):
        if bad >= tc["patience"] and not select_last:
            break
        t0 = time.time()
        model.train()
        ds_tr.set_epoch(epoch)
        opt.zero_grad(set_to_none=True)
        run_loss, n = 0.0, 0
        for i, (x, y) in enumerate(dl_tr):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(x)
                loss = crit(logits[:, 0], y) if n_classes == 1 else crit(logits, y)
            scaler.scale(loss / tc["grad_accum"]).backward()
            if (i + 1) % tc["grad_accum"] == 0 or i + 1 == len(dl_tr):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt); scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            run_loss += loss.item() * len(y); n += len(y)

        p_va = predict(model, dl_va, device, n_classes, amp)
        val = _with_preds(va, p_va, n_classes)
        y_va = torch.tensor(va.label.values, dtype=torch.float32 if n_classes == 1 else torch.long)
        pv = torch.tensor(p_va, dtype=torch.float32).clamp(1e-6, 1 - 1e-6)
        val_loss = (nn.functional.binary_cross_entropy(pv, y_va) if n_classes == 1
                    else nn.functional.nll_loss(pv.log(), y_va)).item()
        ex = exam_level(val, prob_columns(n_classes))
        metric = task_metric(ex, n_classes)
        history.append({"epoch": epoch, "train_loss": run_loss / max(n, 1), "val_loss": val_loss,
                        "val_metric": metric, "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0})
        score = metric if np.isfinite(metric) else -val_loss
        if select_last:  # fixed schedule: validation fold is only monitored, never used for selection
            torch.save(model.state_dict(), fdir / "best.pt")
        elif score > best:
            best, bad = score, 0
            torch.save(model.state_dict(), fdir / "best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "bad": bad,
                    "history": history}, fdir / "last.pt")
        pd.DataFrame(history).to_csv(fdir / "history.csv", index=False)
        log(f"  fold {fold} epoch {epoch}: train_loss {history[-1]['train_loss']:.4f} "
            f"val_loss {val_loss:.4f} val_metric {metric:.4f} ({history[-1]['sec']:.0f}s)")

    model.load_state_dict(torch.load(fdir / "best.pt", map_location=device))
    _with_preds(va, predict(model, dl_va, device, n_classes, amp), n_classes).to_csv(fdir / "val_pred.csv", index=False)
    _with_preds(te, predict(model, dl_te, device, n_classes, amp), n_classes).to_csv(fdir / "test_pred.csv", index=False)
    (fdir / "DONE").touch()


def combine_folds(run_dir: Path, n_folds: int, n_classes: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = prob_columns(n_classes)
    oof = pd.concat([pd.read_csv(run_dir / f"fold{k}" / "val_pred.csv") for k in range(n_folds)])
    tests = [pd.read_csv(run_dir / f"fold{k}" / "test_pred.csv") for k in range(n_folds)]
    test = tests[0].copy()
    test[cols] = np.mean([t[cols].values for t in tests], axis=0)
    return oof, test


def train_run(cfg: dict, task: str, backbone: str, size, folds=None, log=print) -> str:
    dirs = out_dirs(cfg)
    images = pd.read_csv(dirs["cohorts"] / f"{task}_images.csv")
    n_classes = 1 if task == "a" else len(cfg["task_b"]["classes"])
    name = run_name(task, backbone, size) + ("_masked" if cfg["train"].get("mask_markers") else "")
    run_dir = dirs["runs"] / name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"run {name} on {device} ({len(images)} images)")
    for k in folds if folds is not None else range(cfg["n_folds"]):
        train_fold(cfg, task, backbone, size, k, images, n_classes, device, run_dir, log)
    if all((run_dir / f"fold{k}" / "DONE").exists() for k in range(cfg["n_folds"])):
        oof, test = combine_folds(run_dir, cfg["n_folds"], n_classes)
        oof.to_csv(dirs["preds"] / f"{name}_oof.csv", index=False)
        test.to_csv(dirs["preds"] / f"{name}_test.csv", index=False)
    return name
