"""Version 2 follow-up: fair baselines (same lr grid for MSE and PDAL), saved embeddings for the retrieval grid,
and arm E (the hurricane-intensity ResNet-18 recipe trained on the analog train split, for the Version 1 table).

Outputs under <exports>/pdal_v2b/<job>/result.npz. Validation only; the 2024-2025 test split is never read.

Tuning (tc_analogs.v2.train, schedule 'cosine'): lr in LRS, seed 0, up to 40 epochs, patience 8, one epoch of
linear warmup, then cosine to zero at epoch 40. The lr with the lowest best-epoch selection MAE (validation dI24
MAE on all filtered validation windows: kNN k=10 for PDAL, the regression output for MSE) wins; seeds 1 and 2 then
run at it, and the seed-0 tuning run is reused as seed 0.

Arm E: torchvision ResNet-18 (ImageNet weights), fc -> 1, on the single frame at t (the window's anchor frame
from StormWindowDataset, so the windows are exactly arms A/B's), input clipped to 180-320 K and scaled to 0-1,
repeated to 3 channels, no ImageNet normalization, no augmentation; label kt / 185; Adam lr 1e-4, batch 32,
shuffled; L1 loss (scripts/train.py's default and the frozen ensemble's --loss l1); the checkpoint is the first
strict minimum of validation MAE over a fixed epoch budget chosen as the recipe chooses it
(analyze_n5.epochs_for(train windows, 6560 steps, batch 32)), no early stopping. fp32, as train.py. 'E_mse' is the
same with MSE loss. Safety as Version 1 (2 workers, RAM checks in training and evaluation, last.pt resume).
"""
from __future__ import annotations

import csv
import math
import random
import time

import numpy as np
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tc_analogs import v1, v2
from tc_analogs.paths import PATHS
from tc_analogs.storm_windows import StormWindowDataset

OUT = PATHS.exports / "pdal_v2b"
LRS = (1e-4, 3e-4, 1e-3)
FU_EPOCHS, FU_PATIENCE = 40, 8
E_LR, E_BATCH, E_TARGET_STEPS = 1e-4, 32, 6560
LABEL_SCALE = 185.0


def lr_tag(lr):
    return {1e-4: "1e-4", 3e-4: "3e-4", 1e-3: "1e-3"}[lr]


def job_name(kind, lr, seed):
    return f"{kind}_lr{lr_tag(lr)}_s{seed}"


def run_tuned(kind, lr, seed):
    return v2.train(job_name(kind, lr, seed), kind, seed, lam=1.0, lr=lr, epochs=FU_EPOCHS, patience=FU_PATIENCE,
                    schedule="cosine", out_root=OUT)


def best_lr(kind):
    """The lr whose seed-0 run has the lowest best-epoch selection MAE."""
    sel = {}
    for lr in LRS:
        z = np.load(OUT / job_name(kind, lr, 0) / "result.npz")
        sel[lr] = float(z["best_sel"])
    return min(sel, key=sel.get), sel


def frozen_embeddings():
    """Raw frozen ImageNet ResNet-34 pooled features (train and validation) for the retrieval grid."""
    run = OUT / "frozen"
    if (run / "result.npz").exists():
        print(f"{run} done; skipping", flush=True)
        return
    run.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ids, val_ids = v1.splits()
    tr, va = v1.dataset(train_ids), v1.dataset(val_ids)
    model = v1.FrozenFeatures().to(device)
    events = run / "events.log"
    tr_emb = v1.forward_all(model, v1.loader(tr), device, events)
    va_emb = v1.forward_all(model, v1.loader(va), device, events)
    np.savez(run / "result.npz", tr_emb=tr_emb, val_emb=va_emb)
    print(f"frozen: {tr_emb.shape} train, {va_emb.shape} val features", flush=True)


# ---- arm E ---------------------------------------------------------------------------------------------------

def epochs_for(frames, target=E_TARGET_STEPS, batch=E_BATCH):
    """hurricane-intensity analyze_n5.epochs_for: whole epochs whose step total is nearest the target."""
    b = math.ceil(frames / batch)
    return min(range(1, 200), key=lambda e: (abs(e * b - target), e)), b


def single_frame_dataset(ids):
    """Arms A/B's windows (same filters and order), reading only the anchor frame t (window position 2)."""
    ds = StormWindowDataset(PATHS.storm_windows, ids, history=v1.HISTORY, load_positions=(2,))
    v1.release_land_mask()
    return ds


class RecipeNet(nn.Module):
    """hurricane-intensity scripts/train.py's model and input: ResNet-18, fc -> 1, BT clipped and scaled to 0-1
    (done by StormWindowDataset, 180-320 K as TCDataset), one channel repeated to three, no ImageNet normalization.
    StormWindowDataset resized the native crop to 224 before clipping; TCDataset clips first (a negligible
    difference)."""

    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import resnet18

        self.net = resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)

    def forward(self, x):  # x: [B, 1, H, W], already clipped to 180-320 K and scaled to 0-1 by StormWindowDataset
        return self.net(x.repeat(1, 3, 1, 1)).squeeze(1)


@torch.no_grad()
def predict_kt(model, dl, device, ram_log):
    model.eval()
    out = []
    for i, x in enumerate(dl):
        if i % v1.RAM_CHECK_STEPS == 0:
            v1.ram_check(f"evaluation batch {i}", ram_log)
        out.append(model(x.to(device, non_blocking=True)).float().cpu())
    return torch.cat(out).numpy().astype(np.float64) * LABEL_SCALE


def train_e(job, seed, loss="l1", max_seconds=None, monitor=None, out=None):
    run = out or (OUT / job)
    if (run / "result.npz").exists():
        print(f"{run} done; skipping", flush=True)
        return None
    run.mkdir(parents=True, exist_ok=True)
    events = run / "events.log"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    shuffle_gen = torch.Generator().manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ids, val_ids = v1.splits()
    tr, va = single_frame_dataset(train_ids), single_frame_dataset(val_ids)
    tr_storms, _, tr_kt, _ = v1.window_table(tr)
    va_storms, va_t, va_kt, va_fix = v1.window_table(va)
    epochs, batches = epochs_for(len(tr))
    y = torch.tensor(tr_kt / LABEL_SCALE, dtype=torch.float32)
    print(f"{job}: {len(tr)} train windows ({len(set(tr_storms))} storms), {len(va)} val; {epochs} epochs x "
          f"{batches} batches (target {E_TARGET_STEPS} steps), loss {loss}", flush=True)
    train_dl = DataLoader(v1.Indexed(tr), batch_size=E_BATCH, shuffle=True, generator=shuffle_gen,
                          num_workers=v1.WORKERS, pin_memory=True, persistent_workers=v1.WORKERS > 0)
    model = RecipeNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=E_LR)
    crit = nn.L1Loss() if loss == "l1" else nn.MSELoss()
    state = {"epoch": 0, "best": np.inf, "best_epoch": -1, "log": [], "train_s": 0.0}
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["numpy_rng"])
        random.setstate(ck["py_rng"])
        shuffle_gen.set_state(ck["shuffle_rng"])
        if device.type == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        state = ck["state"]
        print(f"resumed from {run / 'last.pt'} after epoch {state['epoch']}", flush=True)
        with open(events, "a") as f:
            f.write(f"resumed after epoch {state['epoch']}\n")
    t_run, peak_ram, stopped = time.time(), 0.0, False
    while state["epoch"] < epochs and not stopped:
        epoch = state["epoch"] + 1
        peak_ram = max(peak_ram, v1.ram_check(f"start of epoch {epoch}", events))
        model.train()
        t0, losses = time.time(), []
        for step, (x, idx) in enumerate(train_dl):
            if step % v1.RAM_CHECK_STEPS == 0:
                peak_ram = max(peak_ram, v1.ram_check(f"epoch {epoch} step {step}", events))
            l_ = crit(model(x.to(device, non_blocking=True)), y[idx].to(device))
            opt.zero_grad()
            l_.backward()
            opt.step()
            losses.append(l_.item())
            if monitor:
                monitor()
            if max_seconds and time.time() - t_run > max_seconds:
                stopped = True
                break
        pred = predict_kt(model, v1.loader(va), device, events)
        mae = float(np.abs(pred - va_kt).mean())
        row = {"epoch": epoch, "steps": len(losses), "train_loss": float(np.mean(losses)), "val_mae": mae,
               "epoch_s": round(time.time() - t0, 1),
               "max_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0,
               "ram_pct": round(psutil.virtual_memory().percent, 1), "partial": stopped}
        state["log"].append(row)
        print(row, flush=True)
        state["epoch"] = epoch
        if mae < state["best"]:  # train.py: first strict minimum
            state.update(best=mae, best_epoch=epoch)
            torch.save(model.state_dict(), run / "best.pt")
        state["train_s"] += time.time() - t0
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "torch_rng": torch.get_rng_state(),
                    "numpy_rng": np.random.get_state(), "py_rng": random.getstate(),
                    "shuffle_rng": shuffle_gen.get_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None, "state": state},
                   run / "last.pt")
    with open(run / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(state["log"][0]))
        w.writeheader()
        w.writerows(state["log"])
    stats = {"peak_ram_pct": peak_ram, "max_gpu_gb": state["log"][-1]["max_gpu_gb"], "epochs": state["epoch"]}
    if max_seconds:
        return stats
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    pred = predict_kt(model, v1.loader(va), device, events)
    np.savez(run / "result.npz", val_storms=va_storms, val_time=va_t, val_kt=va_kt, val_fix=va_fix, val_pred=pred,
             best_epoch=state["best_epoch"], train_s=state["train_s"], epochs=epochs, loss=loss)
    print(f"{job}: best epoch {state['best_epoch']} of {epochs}, val MAE {state['best']:.2f} kt, "
          f"{state['train_s'] / 60:.1f} min", flush=True)
    return stats
