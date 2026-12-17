import numpy as np
import pytest
import torch

from tc_analogs import env_v1


def test_training_window_never_retrieves_its_own_storm(monkeypatch):
    monkeypatch.setattr(env_v1, "K", 5)
    rng = np.random.default_rng(0)
    n = 120
    storms = np.array([f"AL{i % 12:02d}2020" for i in range(n)])
    emb = rng.normal(size=(n, 4)).astype(np.float32)
    emb[storms == "AL002020"] += 0.0  # queries below come from the database itself
    d = torch.cdist(torch.as_tensor(emb), torch.as_tensor(emb)).numpy()
    env = rng.normal(size=(n, 6))
    I, dI = rng.normal(60, 10, n), rng.normal(0, 10, n)
    for w in (0.0, 0.25):
        out, idx = env_v1.analog_products(d, storms, storms, env, env, I, dI, w, leave_storm_out=True)
        assert out.shape == (n, 4)
        assert not (storms[idx] == storms[:, None]).any()
    # without leave-storm-out, a database window's nearest neighbour is itself (distance 0): its own storm
    _, idx = env_v1.analog_products(d, storms, storms, env, env, I, dI, 0.0, leave_storm_out=False)
    assert (storms[idx[:, 0]] == storms).all()


def test_mean_distance_is_image_distance_of_kept(monkeypatch):
    monkeypatch.setattr(env_v1, "K", 3)
    d = np.array([[0.1, 0.2, 0.3, 0.4, 0.5]], dtype=np.float32)
    storms = np.array(["A", "B", "C", "D", "E"])
    env = np.zeros((5, 6))
    out, idx = env_v1.analog_products(d, np.array(["Q"]), storms, np.zeros((1, 6)), env, np.ones(5), np.zeros(5),
                                      0.0, leave_storm_out=True)
    assert list(idx[0]) == [0, 1, 2] and out[0, 3] == pytest.approx(0.2)
