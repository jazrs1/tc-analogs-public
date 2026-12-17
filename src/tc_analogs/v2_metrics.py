"""Version 2 building blocks with no data or GPU: the 2-D label, kNN retrieval products and the metrics.

Definitions used throughout (and in docs/results/pdal_v2.md):
  RI                 dI24 >= 30 kt (24 h intensity change from the window's anchor t)
  tendency           of the TRUE dI24: intensifying > +5 kt, steady within +-5 kt (inclusive), weakening < -5 kt
  category           Saffir-Simpson category of the true intensity at t (analog.category)
  Brier              mean (p - o)^2, o = 1 for an observed RI window
  BSS                1 - Brier / Brier_ref, Brier_ref = Brier of the constant train-split RI rate
  reliability        10 equal-width probability bins on [0, 1] (p = 1 in the last bin): mean forecast,
                     observed frequency, count
  at the 50% threshold, forecast "RI" = p >= 0.5:
    hit rate (POD)               TP / (TP + FN)
    false-alarm ratio (FAR)      FP / (TP + FP)       (share of RI forecasts that were wrong)
    false-alarm rate (POFD)      FP / (FP + TN)       (share of non-RI windows forecast as RI)
"""
from __future__ import annotations

import numpy as np
import torch

from tc_analogs.analog import CATEGORIES, category, metrics

RI_KT = 30.0


class Standardizer:
    """z-scores with train-split statistics only."""

    def __init__(self, train_values):
        v = np.asarray(train_values, dtype=np.float64)
        self.mean, self.std = float(v.mean()), float(v.std())

    def z(self, x):
        return (np.asarray(x, dtype=np.float64) - self.mean) / self.std

    def inverse(self, z):
        return np.asarray(z, dtype=np.float64) * self.std + self.mean


def label_2d(I_t, dI24, std_I, std_dI, lam):
    """[N, 2] label (z(I_t), lam * z(dI24)) with train-split standardizers."""
    return np.stack([std_I.z(I_t), lam * std_dI.z(dI24)], axis=1).astype(np.float32)


def knn_neighbors(query, db, db_storms, k, chunk=512):
    """Indices [Q, k] and distances [Q, k] of each query's k nearest database windows (Euclidean), at most one
    per storm (each storm's nearest window), nearest first; ties broken by database order."""
    query = torch.as_tensor(query, dtype=torch.float32)
    db = torch.as_tensor(db, dtype=torch.float32, device=query.device)
    _, code = np.unique(np.asarray(db_storms), return_inverse=True)
    if k > code.max() + 1:
        raise ValueError(f"k={k} but the database holds only {code.max() + 1} storms")
    idx, dist = [], []
    for i in range(0, len(query), chunk):
        d = torch.cdist(query[i:i + chunk], db).cpu().numpy()
        order = np.argsort(d, axis=1, kind="stable")
        for row, o in zip(d, order):
            _, first = np.unique(code[o], return_index=True)
            nearest = o[np.sort(first)[:k]]
            idx.append(nearest)
            dist.append(row[nearest])
    return np.asarray(idx), np.asarray(dist)


def retrieval_products(nbr_idx, nbr_dist, db_I, db_dI, eps=1e-6):
    """Inverse-distance-weighted products from neighbors: dict of forecast dI24, nowcast I_t, RI probability
    (weighted share of neighbors with dI24 >= 30 kt) and the top-3 neighbor indices (nearest first)."""
    w = 1.0 / (np.asarray(nbr_dist, dtype=np.float64) + eps)
    w = w / w.sum(axis=1, keepdims=True)
    I = np.asarray(db_I, dtype=np.float64)[nbr_idx]
    dI = np.asarray(db_dI, dtype=np.float64)[nbr_idx]
    return {"dI24": (w * dI).sum(1), "I_t": (w * I).sum(1), "p_ri": (w * (dI >= RI_KT)).sum(1),
            "top3": np.asarray(nbr_idx)[:, :3]}


def trend_12h(I_t, I_t_minus_12):
    """12 h trend extrapolation: dI24 = 2 x (I_t - I_{t-12h})."""
    return 2.0 * (np.asarray(I_t, dtype=np.float64) - np.asarray(I_t_minus_12, dtype=np.float64))


def tendency(dI24):
    d = np.asarray(dI24, dtype=np.float64)
    return np.where(d > 5, "intensifying", np.where(d < -5, "weakening", "steady"))


def delta_metrics(pred, true, I_t, basin):
    """dI24 MAE/RMSE/bias overall, by category at t, by tendency of the true dI24, and by basin."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    cat, ten, basin = category(I_t), tendency(true), np.asarray(basin)
    out = {"all": metrics(pred, true)}
    for c in CATEGORIES:
        out[c] = metrics(pred[cat == c], true[cat == c])
    for t in ("intensifying", "steady", "weakening"):
        out[t] = metrics(pred[ten == t], true[ten == t])
    for b in ("AL", "EP"):
        out[b] = metrics(pred[basin == b], true[basin == b])
    return out


def brier(p, o):
    return float(np.mean((np.asarray(p, float) - np.asarray(o, float)) ** 2))


def brier_skill(p, o, base_rate):
    ref = brier(np.full(len(o), base_rate), o)
    return float(1.0 - brier(p, o) / ref) if ref > 0 else float("nan")


def reliability(p, o, bins=10):
    """{bin_lo, bin_hi, mean_p, obs_freq, n} per equal-width bin; empty bins have NaN means."""
    p, o = np.asarray(p, float), np.asarray(o, float)
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    rows = []
    for i in range(bins):
        m = b == i
        rows.append({"bin_lo": edges[i], "bin_hi": edges[i + 1], "n": int(m.sum()),
                     "mean_p": float(p[m].mean()) if m.any() else float("nan"),
                     "obs_freq": float(o[m].mean()) if m.any() else float("nan")})
    return rows


def contingency(p, o, threshold=0.5):
    """Hit rate (POD), false-alarm ratio (FAR) and false-alarm rate (POFD) for forecast RI = p >= threshold."""
    yes, obs = np.asarray(p, float) >= threshold, np.asarray(o, bool)
    tp, fp = int((yes & obs).sum()), int((yes & ~obs).sum())
    fn, tn = int((~yes & obs).sum()), int((~yes & ~obs).sum())
    nan = float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "hit_rate": tp / (tp + fn) if tp + fn else nan,
            "false_alarm_ratio": fp / (tp + fp) if tp + fp else nan,
            "false_alarm_rate": fp / (fp + tn) if fp + tn else nan}


def ri_metrics(p, dI24_true, base_rate):
    o = (np.asarray(dI24_true, float) >= RI_KT).astype(float)
    return {"n": int(len(o)), "n_ri": int(o.sum()), "brier": brier(p, o), "bss": brier_skill(p, o, base_rate),
            "reliability": reliability(p, o), **contingency(p, o)}
