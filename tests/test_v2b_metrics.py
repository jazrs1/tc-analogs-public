"""Hand-checked cases for the follow-up metrics (AUC, AP, F1 threshold, weighting, bootstrap) and the warmup-cosine
schedule."""
import math

import numpy as np
import pytest

from tc_analogs import v2b_metrics as m
from tc_analogs.v2 import warmup_cosine


def test_auc_hand_cases():
    assert m.roc_auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert m.roc_auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert m.roc_auc([0.5, 0.5, 0.5], [1, 0, 0]) == 0.5  # all tied: 1/2
    # pos {0.8, 0.4}, neg {0.6, 0.4}: pairs (0.8>0.6)=1, (0.8>0.4)=1, (0.4<0.6)=0, (0.4=0.4)=0.5 -> 2.5/4
    assert m.roc_auc([0.8, 0.4, 0.6, 0.4], [1, 1, 0, 0]) == pytest.approx(0.625)
    assert math.isnan(m.roc_auc([0.1, 0.2], [0, 0]))


def test_average_precision_hand_case():
    # scores 0.9(+) 0.8(-) 0.7(+) 0.1(-): precision at recall 0.5 is 1, at recall 1 is 2/3 -> AP = 0.5 + 0.5 * 2/3
    assert m.average_precision([0.9, 0.8, 0.7, 0.1], [1, 0, 1, 0]) == pytest.approx(0.5 + 1 / 3)
    # a constant forecast: AP = base rate
    assert m.average_precision([0.3] * 4, [1, 0, 0, 0]) == pytest.approx(0.25)


def test_roc_curve_endpoints_and_f1_threshold():
    fpr, tpr = m.roc_curve([0.9, 0.8, 0.7, 0.1], [1, 0, 1, 0])
    assert (fpr[0], tpr[0], fpr[-1], tpr[-1]) == (0, 0, 1, 1)
    assert m.best_f1_threshold([0.9, 0.8, 0.7, 0.1], [1, 0, 1, 0]) == 0.7  # F1 0.8 at 0.7 beats 0.667 at 0.9
    c = m.contingency_at([0.9, 0.8, 0.7, 0.1], [1, 0, 1, 0], 0.7)
    assert c["hit_rate"] == 1.0 and c["false_alarm_ratio"] == pytest.approx(1 / 3) and c["false_alarm_rate"] == 0.5


def test_softmax_weighting_limits():
    idx = np.array([[0, 1, 2]])
    d = np.array([[0.1, 0.2, 0.9]])
    dI = np.array([40.0, 0.0, -10.0])
    I = np.array([50.0, 60.0, 70.0])
    sharp = m.weighted_products(idx, d, I, dI, 3, "softmax", tau=1e-4)
    assert sharp["dI24"][0] == pytest.approx(40.0) and sharp["p_ri"][0] == pytest.approx(1.0)
    flat = m.weighted_products(idx, d, I, dI, 3, "softmax", tau=1e4)
    assert flat["dI24"][0] == pytest.approx(10.0, abs=1e-2)
    assert m.weighted_products(idx, d, I, dI, 1)["I_t"][0] == 50.0  # k=1: nearest only


def test_storm_bootstrap_resamples_whole_storms():
    storms = np.array(["A"] * 3 + ["B"] * 2 + ["C"])
    for ix in m.storm_bootstrap(storms, n=50, seed=1):
        s = storms[ix]
        for name, size in (("A", 3), ("B", 2), ("C", 1)):
            assert (s == name).sum() % size == 0  # each storm enters with all its windows
        assert len(set(s)) <= 3
    lo, hi, bad = m.ci([1.0, 2.0, np.nan, 3.0])
    assert bad == 1 and lo < hi


def test_forecast_metrics_skill_and_spread():
    true = np.array([0.0, 40.0, -10.0, 10.0])
    out = m.forecast_metrics(true * 0.5, true, np.array([0.1, 0.9, 0.0, 0.2]), mae_persistence=15.0, base_rate=0.25)
    assert out["dI_mae"] == pytest.approx(7.5) and out["dI_skill"] == pytest.approx(0.5)
    assert out["dI_mae_ri"] == pytest.approx(20.0) and out["dI_sd_pred"] == pytest.approx(out["dI_sd_obs"] / 2)
    assert out["auc"] == 1.0


def test_warmup_cosine_schedule():
    f = warmup_cosine(100, 10)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0)
    assert f(10) == pytest.approx(1.0) and f(55) == pytest.approx(0.5) and f(100) == pytest.approx(0.0)
