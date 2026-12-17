"""Calibration diagnostics for probability forecasts of a binary event (numpy only).

  bin_stats             per-bin counts, mean forecast and observed frequency (equal-width or equal-count bins)
  ece                   expected calibration error: sum_k n_k/N |mean p_k - obs freq_k|
  brier_decomposition   Murphy (1973): Brier = reliability - resolution + uncertainty, computed on binned
                        forecasts; the residual (Brier - (REL - RES + UNC)) is the within-bin term the binning drops
  calibrated_null       the ECE / reliability a perfectly calibrated forecaster would show on this sample: outcomes
                        redrawn as independent Bernoulli(p) (Broecker and Smith 2007, "consistency resampling")
"""
from __future__ import annotations

import numpy as np


def bin_index(p, bins=10, strategy="width", ref=None):
    """Bin of each forecast. 'width': [0, 0.1), ..., [0.9, 1]; 'count': quantile edges of `ref` (default p)."""
    p = np.asarray(p, float)
    if strategy == "width":
        edges = np.linspace(0, 1, bins + 1)
    elif strategy == "count":
        edges = np.unique(np.quantile(p if ref is None else ref, np.linspace(0, 1, bins + 1)))
    else:
        raise ValueError(strategy)
    return np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2), len(edges) - 1


def bin_stats(p, y, bins=10, strategy="width"):
    """(counts, mean forecast, observed frequency) per bin; empty bins have NaN means."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    b, nb = bin_index(p, bins, strategy)
    n = np.bincount(b, minlength=nb).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mp = np.bincount(b, p, minlength=nb) / n
        of = np.bincount(b, y, minlength=nb) / n
    return n, mp, of


def ece(p, y, bins=10, strategy="width"):
    n, mp, of = bin_stats(p, y, bins, strategy)
    ok = n > 0
    return float((n[ok] * np.abs(mp[ok] - of[ok])).sum() / n.sum())


def brier_decomposition(p, y, bins=10, strategy="width"):
    """{'brier', 'reliability', 'resolution', 'uncertainty', 'residual', 'obs_rate', 'mean_p'}.

    Uncertainty uses the sample event rate. With binned forecasts, Brier = REL - RES + UNC + residual, where the
    residual collects the within-bin forecast variance and covariance terms (Stephenson et al. 2008); it is 0
    when the forecast is constant within each bin."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    n, mp, of = bin_stats(p, y, bins, strategy)
    ok = n > 0
    N, obar = n.sum(), y.mean()
    rel = float((n[ok] * (mp[ok] - of[ok]) ** 2).sum() / N)
    res = float((n[ok] * (of[ok] - obar) ** 2).sum() / N)
    unc = float(obar * (1 - obar))
    bs = float(((p - y) ** 2).mean())
    return {"brier": bs, "reliability": rel, "resolution": res, "uncertainty": unc,
            "residual": bs - (rel - res + unc), "obs_rate": float(obar), "mean_p": float(p.mean())}


def calibrated_null(p, bins=10, strategy="width", n=2000, seed=0):
    """ECE and reliability of a calibrated forecaster on these forecasts: y* ~ Bernoulli(p), independently.

    Returns {'ece': array[n], 'reliability': array[n], 'freq': array[n, bins]} (freq: observed frequency per
    bin, NaN where empty). Independent draws ignore the correlation of windows within a storm, so this null is
    narrower than the true sampling spread: a result outside it is weaker evidence than it looks."""
    p = np.asarray(p, float)
    rng = np.random.default_rng(seed)
    e, r, f = np.empty(n), np.empty(n), []
    for i in range(n):
        y = (rng.random(p.shape) < p).astype(float)
        e[i] = ece(p, y, bins, strategy)
        r[i] = brier_decomposition(p, y, bins, strategy)["reliability"]
        f.append(bin_stats(p, y, bins, strategy)[2])
    return {"ece": e, "reliability": r, "freq": np.array(f)}
