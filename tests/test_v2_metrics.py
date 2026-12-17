"""Version 2 label, retrieval products and metrics on tiny inputs whose values can be checked by hand."""
import math

import numpy as np
import pytest

from tc_analogs.v2_metrics import (Standardizer, brier, brier_skill, contingency, delta_metrics, knn_neighbors,
                                   label_2d, reliability, retrieval_products, ri_metrics, tendency, trend_12h)


def test_label_2d_uses_train_stats_and_lambda():
    sI, sD = Standardizer([40.0, 60.0]), Standardizer([-10.0, 10.0])  # means 50, 0; stds 10, 10
    lab = label_2d([70.0, 50.0], [20.0, -5.0], sI, sD, lam=2.0)
    np.testing.assert_allclose(lab, [[2.0, 4.0], [0.0, -1.0]])
    assert sI.inverse(sI.z([33.0])).tolist() == pytest.approx([33.0])


def test_knn_neighbors_one_per_storm():
    db = np.array([[0.0], [0.1], [1.0], [3.0]])
    storms = np.array(["A", "A", "B", "C"])
    idx, d = knn_neighbors(np.array([[0.05]]), db, storms, k=3)
    # A's nearest is index 0 (0.05; tie with index 1 broken by order), then B (0.95), then C (2.95)
    assert idx.tolist() == [[0, 2, 3]] and d[0].tolist() == pytest.approx([0.05, 0.95, 2.95])


def test_retrieval_products_hand_checked():
    db_I = np.array([100.0, 50.0, 80.0, 0.0])
    db_dI = np.array([40.0, 0.0, 30.0, -99.0])
    # distances 1, 1, 2 -> weights 1, 1, 0.5 -> normalized 0.4, 0.4, 0.2
    out = retrieval_products(np.array([[0, 1, 2]]), np.array([[1.0, 1.0, 2.0]]), db_I, db_dI, eps=0.0)
    assert out["dI24"][0] == pytest.approx(0.4 * 40 + 0.4 * 0 + 0.2 * 30)   # 22
    assert out["I_t"][0] == pytest.approx(0.4 * 100 + 0.4 * 50 + 0.2 * 80)  # 76
    assert out["p_ri"][0] == pytest.approx(0.4 + 0.2)                       # 40 and 30 count as RI
    assert out["top3"].tolist() == [[0, 1, 2]]


def test_trend_and_tendency():
    assert trend_12h([80.0, 50.0], [70.0, 55.0]).tolist() == [20.0, -10.0]
    assert tendency([6, 5, -5, -5.1, 0]).tolist() == ["intensifying", "steady", "steady", "weakening", "steady"]


def test_delta_metrics_groups():
    pred, true = np.array([10.0, 0.0, -10.0, 40.0]), np.array([20.0, 0.0, -20.0, 35.0])
    m = delta_metrics(pred, true, I_t=[50, 50, 120, 140], basin=["AL", "EP", "AL", "EP"])
    assert m["all"]["mae"] == pytest.approx((10 + 0 + 10 + 5) / 4)
    assert m["all"]["bias"] == pytest.approx((-10 + 0 + 10 + 5) / 4)
    assert m["intensifying"]["n"] == 2 and m["weakening"]["bias"] == 10 and m["steady"]["mae"] == 0
    assert m["TS"]["n"] == 2 and m["C4"]["n"] == 1 and m["C5"]["bias"] == 5
    assert m["AL"]["rmse"] == pytest.approx(10.0) and m["EP"]["mae"] == pytest.approx(2.5)


def test_brier_and_skill():
    p, o = [1.0, 0.0, 0.5, 0.5], [1, 0, 1, 0]
    assert brier(p, o) == pytest.approx((0 + 0 + 0.25 + 0.25) / 4)  # 0.125
    # reference: constant 0.5 -> Brier 0.25 -> BSS = 1 - 0.125/0.25
    assert brier_skill(p, o, 0.5) == pytest.approx(0.5)
    assert brier_skill([0.5] * 4, o, 0.5) == pytest.approx(0.0)


def test_reliability_bins():
    rows = reliability([0.05, 0.05, 0.95, 1.0, 0.55], [0, 1, 1, 1, 0])
    assert len(rows) == 10 and sum(r["n"] for r in rows) == 5
    assert rows[0]["n"] == 2 and rows[0]["obs_freq"] == 0.5 and rows[0]["mean_p"] == pytest.approx(0.05)
    assert rows[9]["n"] == 2 and rows[9]["obs_freq"] == 1.0  # p = 1 falls in the last bin
    assert rows[5]["n"] == 1 and math.isnan(rows[3]["mean_p"])


def test_contingency_and_ri_metrics():
    c = contingency([0.9, 0.6, 0.4, 0.1, 0.5], [1, 0, 1, 0, 0])
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (1, 2, 1, 1)
    assert c["hit_rate"] == 0.5 and c["false_alarm_ratio"] == pytest.approx(2 / 3) and c["false_alarm_rate"] == pytest.approx(2 / 3)
    r = ri_metrics([0.9, 0.1], [35.0, 10.0], base_rate=0.5)
    assert r["n_ri"] == 1 and r["brier"] == pytest.approx(0.01) and r["bss"] == pytest.approx(1 - 0.01 / 0.25)
