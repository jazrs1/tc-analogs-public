"""Version 1: can PDAL embeddings + kNN retrieval estimate current intensity as well as MSE regression?

Arms (same data, input and splits):
  A  ResNet-34 + embedding head, scale-invariant PDAL, storm-deduplicated IDW kNN over train windows
  B  ResNet-34 + regression head, MSE on the z-scored intensity
  C  frozen ImageNet ResNet-34 features + the same kNN
  D  the frozen hurricane-intensity ResNet-18 ensemble, on validation storms it never saw

Each sample is a StormWindowDataset window with history=2 (t-6 h .. t+24 h at 3 h steps; land filter at t
and t+24 h, TS/HU status at t); the input is the 3-frame stack [t-6 h, t-3 h, t] as channels, the label the intensity at t. The 2024-2025
test split is never read: only configs/analog_splits.json's "train" and "val" lists are used.

Selection: A stops early on validation kNN MAE (k=10, all filtered validation windows, patience 5), B on validation
regression MAE; k is tuned in {5, 10, 20, 50} on the same windows. Metrics are reported (v1_report) on validation
windows whose anchor t is a real best-track fix.

Safety (run through scripts/run_v1_queue.py, one job at a time): num_workers=2; system RAM is checked before every
epoch and every RAM_CHECK_STEPS steps, and above RAM_STOP_PERCENT the run saves nothing new, logs why and raises
RamStop (the last completed epoch is in last.pt); every epoch writes last.pt (model, optimizer, RNG and sampler
state, early-stopping state, log) and a rerun resumes from it; a run with result.npz is skipped.
"""
from __future__ import annotations

import csv
import gc
import json
import os
import sys
import time

import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader

from tc_analogs.analog import EmbeddingNet, FrozenFeatures, RegressionNet, StormCappedBatchSampler, knn_predict
from tc_analogs.paths import CONFIGS, PATHS
from tc_analogs.pdal import pdal_loss
from tc_analogs.storm_windows import StormWindowDataset

SPLIT = CONFIGS / "analog_splits.json"
SEEN = CONFIGS / "analog_splits_seen.csv"
OUT = PATHS.exports / "pdal_v1"
KS = (5, 10, 20, 50)
K_EARLY = 10
EPOCHS, PATIENCE, LR, BATCH, PER_STORM = 30, 5, 4e-4, 128, 4
HISTORY = 2
WORKERS = int(os.environ.get("TC_ANALOGS_WORKERS", "2"))  # cap 2; 0 = load in the main process (less RAM)
RAM_STOP_PERCENT = 88.0
RAM_CHECK_STEPS = 10


class RamStop(RuntimeError):
    """System RAM went above RAM_STOP_PERCENT; the run stopped cleanly and can be resumed."""


def ram_check(where, log_path):
    pct = psutil.virtual_memory().percent
    if pct > RAM_STOP_PERCENT:
        msg = f"RAM {pct:.1f}% > {RAM_STOP_PERCENT}% at {where}; stopping (resume from last.pt)"
        with open(log_path, "a") as f:
            f.write(msg + "\n")
        raise RamStop(msg)
    return pct


def splits():
    s = json.loads(SPLIT.read_text())
    return s["train"], s["val"]


def release_land_mask():
    """Drop global_land_mask (a ~0.9 GB array held by the module) once the land filter has run: datasets keep only
    their window lists, so nothing references it afterwards and the next dataset re-imports it."""
    for name in [m for m in sys.modules if m == "global_land_mask" or m.startswith("global_land_mask.")]:
        del sys.modules[name]
    gc.collect()


def dataset(ids, augment=False):
    ds = StormWindowDataset(PATHS.storm_windows, ids, history=HISTORY, load_positions=(0, 1, 2), augment=augment)
    release_land_mask()
    return ds


def window_table(ds):
    """Per-window storm, anchor time, intensity at t, is_fix at t."""
    a = ds.anchor
    storms = np.array([w[0] for w in ds.windows])
    t = np.array([ds.meta[s]["time"][w[1]] for s, w in zip(storms, ds.windows)])
    kt = np.array([ds.meta[s]["intensity"][w[1]] for s, w in zip(storms, ds.windows)], dtype=np.float64)
    fix = np.array([ds.meta[s]["is_fix"][w[2][a]] for s, w in zip(storms, ds.windows)], dtype=bool)
    return storms, t, kt, fix


def collate(batch):
    return torch.stack([b["frames"][:, 0] for b in batch])  # [B, 3, H, W]


def loader(ds, batch=128):
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=WORKERS, pin_memory=True,
                      collate_fn=collate, persistent_workers=False)  # transient: at most 4 workers alive


@torch.no_grad()
def forward_all(model, dl, device, ram_log=None):
    """Model outputs for every batch of dl. With ram_log, system RAM is checked every RAM_CHECK_STEPS batches
    (evaluation passes are where RAM spikes) and RamStop is raised above RAM_STOP_PERCENT."""
    model.eval()
    out = []
    for i, x in enumerate(dl):
        if ram_log is not None and i % RAM_CHECK_STEPS == 0:
            ram_check(f"evaluation batch {i}", ram_log)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            y = model(x.to(device, non_blocking=True))
        out.append(y.float().cpu())
    return torch.cat(out).numpy()


def tune_k(val_emb, train_emb, train_kt, train_storms, val_kt):
    """{k: val predictions}, {k: MAE} and the k with the lowest MAE on all filtered validation windows."""
    q = torch.as_tensor(val_emb).cuda() if torch.cuda.is_available() else val_emb
    preds = {k: knn_predict(q, train_emb, train_kt, train_storms, k)[0] for k in KS}
    maes = {k: float(np.abs(p - val_kt).mean()) for k, p in preds.items()}
    return preds, maes, min(maes, key=maes.get)


class Indexed(torch.utils.data.Dataset):
    """Training items as (frames [3, H, W], index), the index for the label lookup. Module level so spawned
    DataLoader workers on Windows can pickle it."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i]["frames"][:, 0], i


def train(arm, seed, out=None, max_seconds=None):
    """Train arm A or B with one seed. out: run directory (default OUT/<arm>_s<seed>). max_seconds (smoke test):
    stop the epoch loop once exceeded, still evaluate and checkpoint, never write result.npz. Returns run stats."""
    run = out or (OUT / f"{arm}_s{seed}")
    if (run / "result.npz").exists():
        print(f"{run} done; skipping", flush=True)
        return None
    run.mkdir(parents=True, exist_ok=True)
    events = run / "events.log"
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ids, val_ids = splits()
    tr_aug, tr, va = dataset(train_ids, augment=True), dataset(train_ids), dataset(val_ids)
    tr_storms, _, tr_kt, _ = window_table(tr)
    va_storms, va_t, va_kt, va_fix = window_table(va)
    mu, sd = float(tr_kt.mean()), float(tr_kt.std())
    tr_z = torch.tensor((tr_kt - mu) / sd, dtype=torch.float32)
    print(f"{arm} seed {seed}: {len(tr)} train windows ({len(set(tr_storms))} storms), {len(va)} val; "
          f"label mean {mu:.2f} sd {sd:.2f}", flush=True)

    gen = torch.Generator().manual_seed(seed)
    sampler = StormCappedBatchSampler(tr_storms, BATCH, PER_STORM, generator=gen)
    train_dl = DataLoader(Indexed(tr_aug), batch_sampler=sampler, num_workers=WORKERS, pin_memory=True,
                          persistent_workers=WORKERS > 0)
    tr_eval_dl, va_dl = loader(tr), loader(va)
    model = (EmbeddingNet() if arm == "A" else RegressionNet()).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    state = {"epoch": 0, "best": np.inf, "best_epoch": -1, "wait": 0, "log": [], "train_s": 0.0}
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)  # RNG states must stay on CPU
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["numpy_rng"])
        gen.set_state(ck["sampler_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"])
        state = ck["state"]
        print(f"resumed from {run / 'last.pt'} after epoch {state['epoch']}", flush=True)
        with open(events, "a") as f:
            f.write(f"resumed after epoch {state['epoch']}\n")

    t_run = time.time()
    peak_ram = 0.0
    stopped = False
    while state["epoch"] < EPOCHS and state["wait"] < PATIENCE and not stopped:
        epoch = state["epoch"] + 1
        peak_ram = max(peak_ram, ram_check(f"start of epoch {epoch}", events))
        model.train()
        t0, losses = time.time(), []
        for step, (x, idx) in enumerate(train_dl):
            if step % RAM_CHECK_STEPS == 0:
                peak_ram = max(peak_ram, ram_check(f"epoch {epoch} step {step}", events))
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            z = tr_z[idx].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out_ = model(x)
            out_ = out_.float()
            loss = pdal_loss(out_, z[:, None], "scale_invariant") if arm == "A" else torch.mean((out_ - z) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if max_seconds and time.time() - t_run > max_seconds:
                stopped = True
                break
        if arm == "A":
            va_emb, tr_emb = forward_all(model, va_dl, device), forward_all(model, tr_eval_dl, device)
            va_pred = knn_predict(va_emb, tr_emb, tr_kt, tr_storms, K_EARLY)[0]
        else:
            va_pred = forward_all(model, va_dl, device) * sd + mu
        mae = float(np.abs(va_pred - va_kt).mean())
        row = {"epoch": epoch, "steps": len(losses), "train_loss": float(np.mean(losses)), "val_mae": mae,
               "dropped": sampler.dropped, "epoch_s": round(time.time() - t0, 1),
               "max_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0,
               "ram_pct": round(psutil.virtual_memory().percent, 1), "partial": stopped}
        state["log"].append(row)
        print(row, flush=True)
        state["epoch"] = epoch
        if mae < state["best"]:
            state.update(best=mae, best_epoch=epoch, wait=0)
            torch.save(model.state_dict(), run / "best.pt")
        else:
            state["wait"] += 1
        state["train_s"] += time.time() - t0
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "torch_rng": torch.get_rng_state(),
                    "numpy_rng": np.random.get_state(), "sampler_rng": gen.get_state(),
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
    save = dict(val_storms=va_storms, val_time=va_t, val_kt=va_kt, val_fix=va_fix, best_epoch=state["best_epoch"],
                train_s=state["train_s"], label_mu=mu, label_sd=sd)
    if arm == "A":
        va_emb, tr_emb = forward_all(model, va_dl, device), forward_all(model, tr_eval_dl, device)
        preds, maes, k = tune_k(va_emb, tr_emb, tr_kt, tr_storms, va_kt)
        save.update(val_emb=va_emb, k=k, val_pred=preds[k], **{f"val_pred_k{kk}": p for kk, p in preds.items()},
                    k_maes=json.dumps(maes))
    else:
        save.update(val_pred=forward_all(model, va_dl, device) * sd + mu)
    np.savez(run / "result.npz", **save)
    print(f"{arm} seed {seed}: best epoch {state['best_epoch']}, val MAE {state['best']:.2f} kt, "
          f"{state['train_s'] / 60:.1f} min", flush=True)
    return stats


def frozen():
    """Arm C: frozen ImageNet ResNet-34 pooled features + kNN, k tuned on validation."""
    run = OUT / "C"
    if (run / "result.npz").exists():
        print(f"{run} done; skipping", flush=True)
        return
    run.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ids, val_ids = splits()
    tr, va = dataset(train_ids), dataset(val_ids)
    tr_storms, _, tr_kt, _ = window_table(tr)
    va_storms, va_t, va_kt, va_fix = window_table(va)
    model = FrozenFeatures().to(device)
    t0 = time.time()
    tr_emb, va_emb = forward_all(model, loader(tr), device), forward_all(model, loader(va), device)
    preds, maes, k = tune_k(va_emb, tr_emb, tr_kt, tr_storms, va_kt)
    np.savez(run / "result.npz", val_storms=va_storms, val_time=va_t, val_kt=va_kt, val_fix=va_fix, val_emb=va_emb,
             k=k, val_pred=preds[k], k_maes=json.dumps(maes), train_s=time.time() - t0,
             **{f"val_pred_k{kk}": p for kk, p in preds.items()})
    print(f"C: k={k}, val MAEs {maes}", flush=True)


def ensemble():
    """Arm D: hurricane-intensity's scripts/ensemble_eval.py preprocessing and members (SHA-checked), on the
    validation storms the ensemble never saw (seen_by_resnet_ensemble == 0), joined to windows by (storm, t)."""
    import contextlib
    import hashlib
    import os

    import pandas as pd
    import torch.nn as nn
    from hurricane_intensity.dataset import TCDataset
    from torchvision.models import resnet18

    run = OUT / "D"
    if (run / "result.npz").exists():
        print(f"{run} done; skipping", flush=True)
        return
    run.mkdir(parents=True, exist_ok=True)
    members = list(PATHS.ensemble_members)
    expected = [ln.split()[0] for ln in PATHS.ensemble_sha256.read_text().splitlines() if ln.strip()]
    got = [hashlib.sha256(m.read_bytes()).hexdigest() for m in members]
    if got != expected:
        raise SystemExit(f"ensemble members do not match {PATHS.ensemble_sha256}")
    seen = pd.read_csv(SEEN)
    unseen = sorted(seen.query("split == 'val' and seen_by_resnet_ensemble == 0")["atcf_id"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @contextlib.contextmanager
    def cwd(path):  # TCDataset reads ./excluded_crops.txt: build it from hurricane-intensity, as evaluation does
        old = os.getcwd()
        os.chdir(path)
        try:
            yield
        finally:
            os.chdir(old)

    with cwd(PATHS.hurricane_intensity_root):
        ds = TCDataset(str(PATHS.processed), unseen)
    dl = DataLoader(ds, batch_size=32, shuffle=False)
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.to(device)
    P = []
    for c in members:
        model.load_state_dict(torch.load(c, map_location=device))
        model.eval()
        with torch.no_grad():
            P.append(torch.cat([model(x.to(device)).squeeze(1).cpu() for x, _ in dl]).numpy() * 185.0)
    pred = np.stack(P).mean(0)
    key = {(str(a), pd.Timestamp(str(t))): p for a, t, p in zip(ds.df["atcf_id"], ds.df["sample_time"], pred)}
    _, val_ids = splits()
    va = dataset(val_ids)
    va_storms, va_t, va_kt, va_fix = window_table(va)
    d_pred = np.array([key.get((str(s), pd.Timestamp(str(t))), np.nan) if s in unseen else np.nan
                       for s, t in zip(va_storms, va_t)])
    sel = np.isin(va_storms, unseen)
    if np.isnan(d_pred[sel]).any():
        raise SystemExit(f"{int(np.isnan(d_pred[sel]).sum())} unseen validation windows have no ensemble prediction")
    np.savez(run / "result.npz", val_storms=va_storms, val_time=va_t, val_kt=va_kt, val_fix=va_fix, val_pred=d_pred,
             unseen=np.array(unseen))
    print(f"D: {int(sel.sum())} windows from {len(unseen)} unseen validation storms", flush=True)
