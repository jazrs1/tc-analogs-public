"""Version 2: forecast 24 h intensity change (dI24) and RI probability from retrieved analogs.

Label (PDAL arms): 2-D (z(I_t), lam * z(dI24)), z-scored with train-split statistics. Model as in Version 1:
ResNet-34, 256-d L2-normalized head, scale-invariant PDAL, input [t-6 h, t-3 h, t], storm-capped batches,
rotation-only augmentation. Retrieval from the k nearest train windows (one per storm, inverse-distance weights):
dI24 and I_t (weighted means), RI probability (weighted share with dI24 >= 30 kt), top-3 analogs.

Jobs (one result.npz each under <exports>/pdal_v2/<job>/):
  pdal_l<lam>_s<seed>   PDAL + kNN
  mse_s<seed>           ResNet-34, head -> (z I_t, z dI24) by MSE + RI logit by BCE (loss = sum of the three)
  frozen                frozen ImageNet ResNet-34 features + the same kNN
  baselines             persistence (dI24 = 0) and 12 h trend (2 x (I_t - I_{t-12 h}) from HURDAT2)
Selection: PDAL stops early on validation kNN dI24 MAE (k=10), MSE on validation dI24 MAE, patience 5, all filtered
validation windows; k is tuned in {5, 10, 20, 50} on the same windows by dI24 MAE. Reporting (v2_report) uses the
validation eval-eligible windows (t and t+24 h both best-track fixes). The 2024-2025 test split is never read.

Safety as Version 1 (tc_analogs.v1): 2 workers, RAM check before every epoch and every 10 steps with a clean stop
above 88% (RamStop), per-epoch last.pt with resume, result.npz skip.
"""
from __future__ import annotations

import csv
import json
import math
import time

import numpy as np
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tc_analogs import v1
from tc_analogs.analog import EmbeddingNet, StormCappedBatchSampler, _backbone, normalize_input
from tc_analogs.paths import PATHS
from tc_analogs.pdal import pdal_loss, triplet_loss
from tc_analogs.v2_metrics import RI_KT, Standardizer, knn_neighbors, label_2d, retrieval_products, trend_12h

OUT = PATHS.exports / "pdal_v2"
KS = (5, 10, 20, 50)
K_EARLY = 10
EPOCHS, PATIENCE, LR, BATCH, PER_STORM = 30, 5, 4e-4, 128, 4


def table(ds):
    """Per-window storm, anchor time, I_t, dI24, eval flag, basin."""
    a, k = ds.anchor, ds.k24
    storms = np.array([w[0] for w in ds.windows])
    t = np.array([ds.meta[s]["time"][w[1]] for s, w in zip(storms, ds.windows)])
    I = np.array([ds.meta[s]["intensity"][w[2][a]] for s, w in zip(storms, ds.windows)], dtype=np.float64)
    I24 = np.array([ds.meta[s]["intensity"][w[2][a + k]] for s, w in zip(storms, ds.windows)], dtype=np.float64)
    return {"storm": storms, "time": t, "I": I, "dI": I24 - I, "eval": np.asarray(ds.eval_eligible, bool),
            "basin": np.array([s[:2] for s in storms])}


def data():
    train_ids, val_ids = v1.splits()
    tr_aug, tr, va = v1.dataset(train_ids, augment=True), v1.dataset(train_ids), v1.dataset(val_ids)
    return tr_aug, tr, va, table(tr), table(va)


class RegressionRI(nn.Module):
    """ResNet-34 -> Linear 512->256 -> ReLU -> Linear 256->3: (z I_t, z dI24, RI logit)."""

    def __init__(self):
        super().__init__()
        self.backbone = _backbone(True)
        self.head = nn.Sequential(nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Linear(256, 3))

    def forward(self, x):
        return self.head(self.backbone(normalize_input(x)))


def knn_products(q_emb, db_emb, T, k):
    q = torch.as_tensor(q_emb).cuda() if torch.cuda.is_available() else q_emb
    idx, dist = knn_neighbors(q, db_emb, T["storm"], k)
    return retrieval_products(idx, dist, T["I"], T["dI"])


def tune_k(va_emb, tr_emb, TR, VA):
    prods = {k: knn_products(va_emb, tr_emb, TR, k) for k in KS}
    maes = {k: float(np.abs(p["dI24"] - VA["dI"]).mean()) for k, p in prods.items()}
    return prods, maes, min(maes, key=maes.get)


def save_products(path, prods, k, maes, extra):
    p = prods[k]
    np.savez(path, k=k, k_maes=json.dumps(maes), dI24=p["dI24"], I_t=p["I_t"], p_ri=p["p_ri"], top3=p["top3"],
             **{f"dI24_k{kk}": pp["dI24"] for kk, pp in prods.items()}, **extra)


class LastFrame(nn.Module):
    """Single-frame ablation: feed the frame at t (the last channel) to all three input channels."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x[:, -1:].expand(-1, 3, -1, -1))


def warmup_cosine(total_steps, warmup_steps):
    """LR multiplier: linear warmup from 1/warmup_steps to 1, then cosine to 0 at total_steps (fixed up front)."""
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))))
    return f


def train(job, kind, seed, lam=1.0, out=None, max_seconds=None, monitor=None, lr=LR, epochs=EPOCHS,
          patience=PATIENCE, schedule=None, out_root=None, warmup_epochs=1, label="2d", frames=3,
          loss="scale_invariant"):
    """kind 'pdal' or 'mse'. Returns run stats; raises v1.RamStop on high RAM (resumable).
    schedule None: constant lr (Version 2 as run). 'cosine': per-step linear warmup over warmup_epochs, then cosine
    to zero over `epochs` epochs (horizon in steps fixed at the start and kept in last.pt). out_root: directory for
    <job>/ (default OUT). PDAL runs save the validation and train embeddings of the best checkpoint.
    Ablations (PDAL only): label '2d' (z(I_t), lam z(dI24)) or '1d' (z(I_t)); frames 3 (the [t-6 h, t-3 h, t]
    stack) or 1 (the frame at t repeated into the three channels); loss 'scale_invariant', 'plain', 'absolute'
    (tc_analogs.pdal) or 'triplet' (tc_analogs.pdal.triplet_loss on the same label)."""
    run = out or ((out_root or OUT) / job)
    if (run / "result.npz").exists():
        print(f"{run} done; skipping", flush=True)
        return None
    run.mkdir(parents=True, exist_ok=True)
    events = run / "events.log"
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_aug, tr, va, TR, VA = data()
    sI, sD = Standardizer(TR["I"]), Standardizer(TR["dI"])
    if kind == "pdal":
        y = torch.tensor(label_2d(TR["I"], TR["dI"], sI, sD, lam))
        if label == "1d":
            y = y[:, :1].contiguous()
        elif label != "2d":
            raise ValueError(f"unknown label {label!r}")
    else:
        y = torch.tensor(np.stack([sI.z(TR["I"]), sD.z(TR["dI"]), (TR["dI"] >= RI_KT).astype(float)], 1),
                         dtype=torch.float32)
    print(f"{job}: {len(tr)} train windows, {len(va)} val ({int(VA['eval'].sum())} eval-eligible); "
          f"I {sI.mean:.1f}+-{sI.std:.1f}, dI24 {sD.mean:.1f}+-{sD.std:.1f}, train RI rate "
          f"{(TR['dI'] >= RI_KT).mean():.3f}", flush=True)

    gen = torch.Generator().manual_seed(seed)
    sampler = StormCappedBatchSampler(TR["storm"], BATCH, PER_STORM, generator=gen)
    train_dl = DataLoader(v1.Indexed(tr_aug), batch_sampler=sampler, num_workers=v1.WORKERS, pin_memory=True,
                          persistent_workers=v1.WORKERS > 0)
    model = EmbeddingNet() if kind == "pdal" else RegressionRI()
    if frames == 1:
        model = LastFrame(model)
    elif frames != 3:
        raise ValueError(f"frames must be 1 or 3, got {frames}")
    model = model.to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = None
    if schedule == "cosine":
        probe = StormCappedBatchSampler(TR["storm"], BATCH, PER_STORM, generator=torch.Generator().manual_seed(10_000))
        steps_per_epoch = len(list(probe))  # the storm cap makes ~64 batches, not ceil(n / 128); own generator
        horizon = (epochs * steps_per_epoch, warmup_epochs * steps_per_epoch)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(*horizon))
    elif schedule is not None:
        raise ValueError(f"unknown schedule {schedule!r}")
    bce = nn.BCEWithLogitsLoss()

    def evaluate():
        if kind == "pdal":
            va_emb = v1.forward_all(model, v1.loader(va), device, events)
            tr_emb = v1.forward_all(model, v1.loader(tr), device, events)
            return knn_products(va_emb, tr_emb, TR, K_EARLY)["dI24"], (va_emb, tr_emb)
        out_ = v1.forward_all(model, v1.loader(va), device, events)
        return sD.inverse(out_[:, 1]), out_

    state = {"epoch": 0, "best": np.inf, "best_epoch": -1, "wait": 0, "log": [], "train_s": 0.0}
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["numpy_rng"])
        gen.set_state(ck["sampler_rng"])
        if device.type == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        state = ck["state"]
        if sched is not None:
            sched.load_state_dict(ck["sched"])
        print(f"resumed from {run / 'last.pt'} after epoch {state['epoch']}", flush=True)
        with open(events, "a") as f:
            f.write(f"resumed after epoch {state['epoch']}\n")

    t_run, peak_ram, stopped = time.time(), 0.0, False
    while state["epoch"] < epochs and state["wait"] < patience and not stopped:
        epoch = state["epoch"] + 1
        peak_ram = max(peak_ram, v1.ram_check(f"start of epoch {epoch}", events))
        model.train()
        t0, losses = time.time(), []
        for step, (x, idx) in enumerate(train_dl):
            if step % v1.RAM_CHECK_STEPS == 0:
                peak_ram = max(peak_ram, v1.ram_check(f"epoch {epoch} step {step}", events))
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            yb = y[idx].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                o = model(x)
            o = o.float()
            if kind == "pdal":
                loss_ = triplet_loss(o, yb) if loss == "triplet" else pdal_loss(o, yb, loss)
            else:
                loss_ = ((o[:, 0] - yb[:, 0]) ** 2).mean() + ((o[:, 1] - yb[:, 1]) ** 2).mean() + bce(o[:, 2], yb[:, 2])
            opt.zero_grad(set_to_none=True)
            loss_.backward()
            opt.step()
            if sched is not None:
                sched.step()
            losses.append(loss_.item())
            if monitor:
                monitor()
            if max_seconds and time.time() - t_run > max_seconds:
                stopped = True
                break
        pred_dI, _ = evaluate()
        mae = float(np.abs(pred_dI - VA["dI"]).mean())
        row = {"epoch": epoch, "steps": len(losses), "train_loss": float(np.mean(losses)), "val_dI24_mae": mae,
               "dropped": sampler.dropped, "epoch_s": round(time.time() - t0, 1),
               "max_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0,
               "ram_pct": round(psutil.virtual_memory().percent, 1), "partial": stopped,
               "lr_end": opt.param_groups[0]["lr"]}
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
                    "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None, "state": state,
                    "sched": sched.state_dict() if sched is not None else None},
                   run / "last.pt")
    with open(run / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(state["log"][0]))
        w.writeheader()
        w.writerows(state["log"])
    stats = {"peak_ram_pct": peak_ram, "max_gpu_gb": state["log"][-1]["max_gpu_gb"], "epochs": state["epoch"]}
    if max_seconds:
        return stats

    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    extra = dict(best_epoch=state["best_epoch"], train_s=state["train_s"], lam=lam, lr=lr, best_sel=state["best"],
                 label=label, frames=frames, loss=loss,
                 epochs_run=state["epoch"])
    if kind == "pdal":
        _, (va_emb, tr_emb) = evaluate()
        prods, maes, k = tune_k(va_emb, tr_emb, TR, VA)
        save_products(run / "result.npz", prods, k, maes, dict(extra, val_emb=va_emb, tr_emb=tr_emb))
    else:
        _, o = evaluate()
        np.savez(run / "result.npz", dI24=sD.inverse(o[:, 1]), I_t=sI.inverse(o[:, 0]),
                 p_ri=1.0 / (1.0 + np.exp(-o[:, 2])), **extra)
    print(f"{job}: best epoch {state['best_epoch']}, val dI24 MAE {state['best']:.2f} kt, "
          f"{state['train_s'] / 60:.1f} min", flush=True)
    return stats


def frozen():
    run = OUT / "frozen"
    if (run / "result.npz").exists():
        print(f"{run} done; skipping", flush=True)
        return
    run.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, tr, va, TR, VA = data()
    model = v1.FrozenFeatures().to(device)
    t0 = time.time()
    tr_emb, va_emb = v1.forward_all(model, v1.loader(tr), device), v1.forward_all(model, v1.loader(va), device)
    prods, maes, k = tune_k(va_emb, tr_emb, TR, VA)
    save_products(run / "result.npz", prods, k, maes, dict(train_s=time.time() - t0, val_emb=va_emb))
    print(f"frozen: k={k}, val dI24 MAEs {maes}", flush=True)


def best_track_intensity(storm, times):
    """HURDAT2 intensity linearly interpolated to `times` (every status kept, so the track extends before
    genesis where HURDAT2 has records); NaN outside the track. Reads the hurricane-intensity HURDAT2 files
    read-only through its parser (which refuses the storms on its exclusion list)."""
    import pandas as pd
    from hurricane_intensity import config, hurdat2

    path = config.HURDAT2_CACHE_PATH if storm.startswith("AL") else hurdat2.verify_pinned_hurdat2(
        config.HURDAT2_EP_CACHE_PATH)
    _, fixes = hurdat2.parse_storm(storm, path, include_statuses=("TD", "TS", "HU", "EX", "SD", "SS", "LO", "WV",
                                                                    "DB"))
    ft = (fixes["time"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()
    q = (pd.to_datetime(pd.Series(times), utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()
    return np.interp(q, ft, fixes["wind_kt"].to_numpy(float), left=np.nan, right=np.nan)


def baselines():
    """Persistence and 12 h trend for every validation window (no training, no images). Where t-12 h precedes the
    storm's HURDAT2 track the trend falls back to persistence; the count is saved."""
    import pandas as pd

    run = OUT / "baselines"
    if (run / "result.npz").exists():
        print(f"{run} done; skipping", flush=True)
        return
    run.mkdir(parents=True, exist_ok=True)
    train_ids, val_ids = v1.splits()
    VA = table(v1.dataset(val_ids))
    I12 = np.full(len(VA["storm"]), np.nan)
    for s in np.unique(VA["storm"]):
        m = VA["storm"] == s
        I12[m] = best_track_intensity(s, pd.to_datetime(VA["time"][m], utc=True) - pd.Timedelta(hours=12))
    trend = trend_12h(VA["I"], I12)
    fallback = np.isnan(trend)
    trend[fallback] = 0.0
    np.savez(run / "result.npz", persistence=np.zeros(len(trend)), trend=trend, trend_fallback=fallback,
             I_t_minus_12=I12)
    print(f"baselines: {len(trend)} windows, trend fell back to persistence for {int(fallback.sum())}", flush=True)


def tables():
    """Train and validation window tables for the report (top-3 analog lookup, train RI rate)."""
    path = OUT / "tables.npz"
    if path.exists():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    train_ids, val_ids = v1.splits()
    TR, VA = table(v1.dataset(train_ids)), table(v1.dataset(val_ids))
    np.savez(path, **{f"tr_{k}": v for k, v in TR.items()}, **{f"va_{k}": v for k, v in VA.items()})
    print(f"tables: {len(TR['storm'])} train, {len(VA['storm'])} val windows", flush=True)
