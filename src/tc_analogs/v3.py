"""Version 3 ablations of the tuned PDAL configuration (validation only; the 2024-2025 test split is never read).

Base (the Version 2 follow-up's tuned PDAL, reused from <exports>/pdal_v2b/pdal_lr1e-4_s{0,1,2}): ResNet-34 +
256-d L2-normalized head, 2-D label (z(I_t), lam z(dI24)) with lam = 1, 3-frame input [t-6 h, t-3 h, t],
scale-invariant PDAL, AdamW lr 1e-4, one warmup epoch then cosine to zero at epoch 40, patience 8 on validation
kNN (k=10) dI24 MAE, batch 128 with at most 4 windows per storm, rotation augmentation. Retrieval for reporting:
k = 50 storm-deduplicated neighbours with inverse-distance weights, from the saved embeddings.

Each ablation changes one thing from the base and runs seeds 0-2 under <exports>/pdal_v3/<name>_s<seed>/.
"""
from __future__ import annotations

from tc_analogs import v2, v2b
from tc_analogs.paths import PATHS

OUT = PATHS.exports / "pdal_v3"
LR = 1e-4
K_REPORT = 50
SEEDS = (0, 1, 2)
BASE = dict(lam=1.0, label="2d", frames=3, loss="scale_invariant")
ABLATIONS = {
    "label_1d": dict(label="1d"),
    "frames_1": dict(frames=1),
    "lam_0.5": dict(lam=0.5),
    "lam_2": dict(lam=2.0),
    "loss_plain": dict(loss="plain"),
    "loss_absolute": dict(loss="absolute"),
    "loss_triplet": dict(loss="triplet"),
}


def run_dir(name, seed):
    if name == "base":
        return v2b.OUT / v2b.job_name("pdal", LR, seed)
    return OUT / f"{name}_s{seed}"


def run_ablation(name, seed, **kw):
    cfg = dict(BASE, **ABLATIONS[name])
    return v2.train(f"{name}_s{seed}", "pdal", seed, lam=cfg["lam"], lr=LR, epochs=v2b.FU_EPOCHS,
                    patience=v2b.FU_PATIENCE, schedule="cosine", out_root=OUT, label=cfg["label"],
                    frames=cfg["frames"], loss=cfg["loss"], **kw)
