"""PDAL encoder training on an arbitrary storm list (frozen configuration, configs/final_config.yaml), for the
leave-one-season-out folds (env_v2: fixed epoch count, no selection set) and the longer-history encoder
(explore_v1: 6 input frames, early stopping on the 2023 validation storms as the frozen config does).

Frozen config: ResNet-34 (ImageNet) + 256-d L2-normalized head, 2-D label (z(I_t), z(dI24)) with lambda = 1 and
train-window standardization, scale-invariant PDAL, AdamW lr 1e-4, batch 128 with at most 4 windows per storm,
1 warmup epoch then cosine to zero at epoch 40, bf16 autocast, one rotation per window.
Safety as Version 1: RAM checks in training and every evaluation pass (RamStop above 88%), per-epoch last.pt with
resume, result.npz skip. No storm after 2023 is ever loaded (asserted).
"""
from __future__ import annotations

import csv
import time

import numpy as np
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tc_analogs import v1, v2
from tc_analogs.analog import EmbeddingNet, StormCappedBatchSampler
from tc_analogs.paths import PATHS
from tc_analogs.pdal import pdal_loss
from tc_analogs.storm_windows import StormWindowDataset
from tc_analogs.v2_metrics import Standardizer, label_2d

LR, BATCH, PER_STORM, HORIZON, WARMUP = 1e-4, 128, 4, 40, 1
PATIENCE, K_EARLY = 8, 10


def assert_years(ids):
    bad = [s for s in ids if int(s[-4:]) > 2023]
    if bad:
        raise ValueError(f"storms after 2023 are never loaded (test split): {bad[:5]}")
    return list(ids)


def dataset(ids, history=2, positions=(0, 1, 2), augment=False):
    ds = StormWindowDataset(PATHS.storm_windows, assert_years(ids), history=history, load_positions=positions,
                            augment=augment)
    v1.release_land_mask()
    return ds


class MultiFrameNet(nn.Module):
    """EmbeddingNet on n_ch input frames: the first conv's pretrained RGB weights averaged over RGB and repeated
    n_ch times; input normalized with the RGB-averaged ImageNet mean and SD."""

    def __init__(self, n_ch):
        super().__init__()
        self.net = EmbeddingNet()
        c1 = self.net.backbone.conv1
        w = c1.weight.data.mean(1, keepdim=True).repeat(1, n_ch, 1, 1)
        self.net.backbone.conv1 = nn.Conv2d(n_ch, 64, 7, stride=2, padding=3, bias=False)
        self.net.backbone.conv1.weight.data.copy_(w)
        self.mean, self.std = 0.449, 0.226  # (0.485 + 0.456 + 0.406) / 3, (0.229 + 0.224 + 0.225) / 3

    def forward(self, x):
        b = self.net.backbone
        x = (x - self.mean) / self.std
        z = self.net.head(b(x))
        return z / z.norm(dim=1, keepdim=True).clamp_min(1e-8)


def make_model(n_ch):
    return EmbeddingNet() if n_ch == 3 else MultiFrameNet(n_ch)


def train_encoder(run, train_ids, seed=0, fixed_epochs=None, select_ids=None, embed=None, history=2,
                  positions=(0, 1, 2), max_seconds=None, monitor=None):
    """Exactly one of fixed_epochs (keep the final weights) / select_ids (early stopping on validation kNN k=10
    dI24 MAE over those storms' filtered windows, patience 8, best weights). embed: {name: storm ids} whose window
    embeddings (and window tables) are saved in result.npz with the final model."""
    if (fixed_epochs is None) == (select_ids is None):
        raise ValueError("give exactly one of fixed_epochs / select_ids")
    run.mkdir(parents=True, exist_ok=True)
    if (run / "result.npz").exists():
        print(f"{run} done; skipping", flush=True)
        return None
    events = run / "events.log"
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kw = dict(history=history, positions=positions)
    tr_aug, tr = dataset(train_ids, augment=True, **kw), dataset(train_ids, **kw)
    TR = v2.table(tr)
    va, VA = (dataset(select_ids, **kw), None) if select_ids is not None else (None, None)
    if va is not None:
        VA = v2.table(va)
    sI, sD = Standardizer(TR["I"]), Standardizer(TR["dI"])
    y = torch.tensor(label_2d(TR["I"], TR["dI"], sI, sD, 1.0))
    gen = torch.Generator().manual_seed(seed)
    sampler = StormCappedBatchSampler(TR["storm"], BATCH, PER_STORM, generator=gen)
    dl = DataLoader(v1.Indexed(tr_aug), batch_sampler=sampler, num_workers=v1.WORKERS, pin_memory=True,
                    persistent_workers=v1.WORKERS > 0)
    model = make_model(len(positions)).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    probe = StormCappedBatchSampler(TR["storm"], BATCH, PER_STORM, generator=torch.Generator().manual_seed(10_000))
    spe = len(list(probe))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, v2.warmup_cosine(HORIZON * spe, WARMUP * spe))
    max_epochs = fixed_epochs if fixed_epochs is not None else HORIZON
    print(f"{run.name}: {len(tr)} train windows ({len(set(TR['storm']))} storms), "
          f"{'fixed %d epochs' % fixed_epochs if fixed_epochs else 'early stopping on %d windows' % len(va)}, "
          f"{len(positions)} frames", flush=True)
    state = {"epoch": 0, "best": np.inf, "best_epoch": -1, "wait": 0, "log": [], "train_s": 0.0}
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["numpy_rng"])
        gen.set_state(ck["sampler_rng"])
        if device.type == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        state = ck["state"]
        print(f"resumed after epoch {state['epoch']}", flush=True)
        with open(events, "a") as f:
            f.write(f"resumed after epoch {state['epoch']}\n")

    def embed_ds(ds):
        return v1.forward_all(model, v1.loader(ds), device, events)

    t_run, peak, stopped = time.time(), 0.0, False
    while state["epoch"] < max_epochs and state["wait"] < PATIENCE and not stopped:
        epoch = state["epoch"] + 1
        peak = max(peak, v1.ram_check(f"start of epoch {epoch}", events))
        model.train()
        t0, losses = time.time(), []
        for step, (x, idx) in enumerate(dl):
            if step % v1.RAM_CHECK_STEPS == 0:
                peak = max(peak, v1.ram_check(f"epoch {epoch} step {step}", events))
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                o = model(x)
            loss = pdal_loss(o.float(), y[idx].to(device), "scale_invariant")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            if monitor:
                monitor()
            if max_seconds and time.time() - t_run > max_seconds:
                stopped = True
                break
        row = {"epoch": epoch, "steps": len(losses), "train_loss": float(np.mean(losses)),
               "epoch_s": round(time.time() - t0, 1), "lr_end": opt.param_groups[0]["lr"],
               "max_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0,
               "ram_pct": round(psutil.virtual_memory().percent, 1), "partial": stopped, "val_dI24_mae": np.nan}
        if va is not None:
            q = embed_ds(va)
            db = embed_ds(tr)
            mae = float(np.abs(v2.knn_products(q, db, TR, K_EARLY)["dI24"] - VA["dI"]).mean())
            row["val_dI24_mae"] = mae
            if mae < state["best"]:
                state.update(best=mae, best_epoch=epoch, wait=0)
                torch.save(model.state_dict(), run / "best.pt")
            else:
                state["wait"] += 1
        state["log"].append(row)
        print(row, flush=True)
        state["epoch"] = epoch
        state["train_s"] += time.time() - t0
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
                    "sampler_rng": gen.get_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None, "state": state},
                   run / "last.pt")
    with open(run / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(state["log"][0]))
        w.writeheader()
        w.writerows(state["log"])
    if max_seconds:
        return {"peak_ram_pct": peak, "epochs": state["epoch"]}
    if va is not None:
        model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    else:
        torch.save(model.state_dict(), run / "final.pt")
    out = dict(train_s=state["train_s"], best_epoch=state["best_epoch"], epochs_run=state["epoch"],
               best_sel=state["best"], peak_ram_pct=peak,
               max_gpu_gb=max(r["max_gpu_gb"] for r in state["log"]))
    for name, ids in (embed or {}).items():
        ds = dataset(ids, **kw)
        T = v2.table(ds)
        out[f"emb_{name}"] = embed_ds(ds)
        for k, v in T.items():
            out[f"{name}_{k}"] = v
    np.savez(run / "result.npz", **out)
    (run / "last.pt").unlink(missing_ok=True)
    print(f"{run.name}: {state['epoch']} epochs, {state['train_s'] / 60:.1f} min", flush=True)
    return {"peak_ram_pct": peak, "epochs": state["epoch"]}
