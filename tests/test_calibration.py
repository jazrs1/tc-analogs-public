import numpy as np
import pytest

from tc_analogs import calibration as C


def test_bins_and_hand_values():
    p = np.array([0.05, 0.05, 0.15, 0.95])
    y = np.array([0, 1, 0, 1])
    n, mp, of = C.bin_stats(p, y)
    assert n[0] == 2 and n[1] == 1 and n[9] == 1 and np.isnan(mp[5])
    assert mp[0] == pytest.approx(0.05) and of[0] == pytest.approx(0.5)
    # ECE = (2*|0.05-0.5| + 1*|0.15-0| + 1*|0.95-1|) / 4
    assert C.ece(p, y) == pytest.approx((0.9 + 0.15 + 0.05) / 4)


def test_decomposition_exact_when_constant_within_bins():
    rng = np.random.default_rng(1)
    p = rng.choice([0.05, 0.25, 0.55, 0.85], 500)
    y = (rng.random(500) < p).astype(float)
    d = C.brier_decomposition(p, y)
    assert d["residual"] == pytest.approx(0.0, abs=1e-12)
    assert d["brier"] == pytest.approx(d["reliability"] - d["resolution"] + d["uncertainty"])
    assert d["uncertainty"] == pytest.approx(y.mean() * (1 - y.mean()))


def test_residual_small_for_spread_forecasts():
    rng = np.random.default_rng(2)
    p = rng.random(4000)
    y = (rng.random(4000) < p).astype(float)
    d = C.brier_decomposition(p, y)
    assert abs(d["residual"]) < 0.01


def test_calibrated_null_contains_calibrated_and_rejects_biased():
    rng = np.random.default_rng(3)
    p = rng.beta(1, 8, 600)
    y = (rng.random(600) < p).astype(float)
    null = C.calibrated_null(p, n=500, seed=0)
    assert (null["ece"] >= C.ece(p, y)).mean() > 0.05  # calibrated: not in the far tail
    biased = np.clip(p * 3, 0, 1)
    nb = C.calibrated_null(biased, n=500, seed=0)
    assert (nb["ece"] >= C.ece(biased, y)).mean() < 0.01


def test_count_bins():
    p = np.linspace(0, 1, 100)
    n, _, _ = C.bin_stats(p, p > 0.5, bins=4, strategy="count")
    assert n.sum() == 100 and n.min() >= 24
