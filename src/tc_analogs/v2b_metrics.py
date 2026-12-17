"""Follow-up metrics: ranking (ROC-AUC, precision-recall, average precision), the F1-best threshold, forecast
spread, kNN weighting variants and a storm-level bootstrap. numpy only (no scikit-learn in the environment);
the definitions follow scikit-learn's (roc_auc_score with ties counted 1/2, average_precision_score as the
step-wise sum of precision x recall increments)."""
from __future__ import annotations

import numpy as np

from tc_analogs.v2_metrics import RI_KT


def roc_curve(p, y):
    """(false positive rate, true positive rate) at every distinct threshold, from (0, 0) to (1, 1)."""
    p, y = np.asarray(p, float), np.asarray(y, bool)
    order = np.argsort(-p, kind="stable")
    p, y = p[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]  # last index of each distinct score
    tp, fp = np.cumsum(y)[last], np.cumsum(~y)[last]
    P, N = y.sum(), (~y).sum()
    return np.r_[0, fp / max(N, 1)], np.r_[0, tp / max(P, 1)]


def roc_auc(p, y):
    """Mann-Whitney AUC (ties count 1/2); NaN when y has a single class."""
    p, y = np.asarray(p, float), np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inv]  # average ranks, 1-based
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def pr_curve(p, y):
    """(recall, precision) at every distinct threshold, highest threshold first."""
    p, y = np.asarray(p, float), np.asarray(y, bool)
    order = np.argsort(-p, kind="stable")
    p, y = p[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    tp, fp = np.cumsum(y)[last], np.cumsum(~y)[last]
    return tp / max(y.sum(), 1), tp / (tp + fp)


def average_precision(p, y):
    """sum_n (R_n - R_{n-1}) P_n over distinct thresholds (scikit-learn's definition); NaN without positives."""
    y = np.asarray(y, bool)
    if y.sum() == 0:
        return float("nan")
    r, prec = pr_curve(p, y)
    return float(np.sum(np.diff(np.r_[0.0, r]) * prec))


def contingency_at(p, y, thr):
    """Hit rate (POD), false-alarm ratio and false-alarm rate (POFD) for 'forecast RI' = p >= thr."""
    f, y = np.asarray(p, float) >= thr, np.asarray(y, bool)
    tp, fp, fn, tn = (f & y).sum(), (f & ~y).sum(), (~f & y).sum(), (~f & ~y).sum()
    nan = float("nan")
    return {"hit_rate": tp / (tp + fn) if tp + fn else nan, "false_alarm_ratio": fp / (tp + fp) if tp + fp else nan,
            "false_alarm_rate": fp / (fp + tn) if fp + tn else nan,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else nan, "n_forecast": int(f.sum())}


def best_f1_threshold(p, y):
    """The threshold (one of the distinct forecast values) with the highest F1; ties go to the higher threshold."""
    p = np.asarray(p, float)
    best, best_f1 = float("nan"), -1.0
    for thr in np.unique(p)[::-1]:
        f1 = contingency_at(p, y, thr)["f1"]
        if f1 > best_f1:
            best, best_f1 = float(thr), f1
    return best


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def forecast_metrics(dI_pred, dI_true, p_ri, mae_persistence, base_rate, I_pred=None, I_true=None):
    """The follow-up's headline metrics for one run on one window set."""
    e = np.asarray(dI_pred, float) - np.asarray(dI_true, float)
    y = np.asarray(dI_true) >= RI_KT
    mae = float(np.abs(e).mean())
    out = {"dI_mae": mae, "dI_rmse": float(np.sqrt((e ** 2).mean())), "dI_bias": float(e.mean()),
           "dI_skill": 1.0 - mae / mae_persistence, "dI_mae_ri": float(np.abs(e[y]).mean()) if y.any() else np.nan,
           "dI_sd_pred": float(np.std(dI_pred)), "dI_sd_obs": float(np.std(dI_true)), "n": int(len(e)),
           "n_ri": int(y.sum())}
    if p_ri is not None:
        b = brier(p_ri, y)
        out.update(brier=b, bss=1.0 - b / brier(np.full(len(y), base_rate), y), auc=roc_auc(p_ri, y),
                   ap=average_precision(p_ri, y))
    if I_pred is not None:
        out["now_mae"] = float(np.abs(np.asarray(I_pred, float) - np.asarray(I_true, float)).mean())
    return out


def weighted_products(nbr_idx, nbr_dist, db_I, db_dI, k, weighting="idw", tau=None, eps=1e-6):
    """Products from the first k (nearest-first) neighbours. weighting 'idw': 1 / (d + eps); 'softmax':
    exp(-(d - d_min) / tau), the row minimum subtracted for stability (the weights are unchanged by it)."""
    d = np.asarray(nbr_dist, np.float64)[:, :k]
    idx = np.asarray(nbr_idx)[:, :k]
    if weighting == "idw":
        w = 1.0 / (d + eps)
    elif weighting == "softmax":
        w = np.exp(-(d - d[:, :1]) / tau)
    else:
        raise ValueError(weighting)
    w = w / w.sum(1, keepdims=True)
    I, dI = np.asarray(db_I, np.float64)[idx], np.asarray(db_dI, np.float64)[idx]
    return {"dI24": (w * dI).sum(1), "I_t": (w * I).sum(1), "p_ri": (w * (dI >= RI_KT)).sum(1), "top3": idx[:, :3]}


def storm_bootstrap(storms, n=1000, seed=0):
    """n resamples of whole storms with replacement: a list of window-index arrays (each storm's windows repeated
    as often as the storm is drawn). The same list is used for every arm, so differences are paired."""
    storms = np.asarray(storms)
    uniq = np.unique(storms)
    members = [np.flatnonzero(storms == s) for s in uniq]
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[j] for j in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n)]


def ci(values, level=0.95):
    """Percentile interval of the finite bootstrap values, and how many were not finite (dropped)."""
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    if not ok.any():
        return (float("nan"), float("nan"), int((~ok).sum()))
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(v[ok], [a, 100 - a])
    return (float(lo), float(hi), int((~ok).sum()))
