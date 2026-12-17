import numpy as np
import torch

from tc_analogs.env_v0 import rerank
from tc_analogs.v2_metrics import knn_neighbors


def data(seed=0, n_db=400, n_q=30, n_storms=60):
    rng = np.random.default_rng(seed)
    db = rng.normal(size=(n_db, 8)).astype(np.float32)
    q = rng.normal(size=(n_q, 8)).astype(np.float32)
    storms = np.array([f"AL{i % n_storms:02d}2020" for i in rng.permutation(n_db)])
    env_db, env_q = rng.normal(size=(n_db, 6)), rng.normal(size=(n_q, 6))
    env_db[::7] = np.nan  # windows without predictors
    return db, q, storms, env_db, env_q


def test_w0_reproduces_image_knn_exactly():
    db, q, storms, env_db, env_q = data()
    d = torch.cdist(torch.as_tensor(q), torch.as_tensor(db)).numpy()
    for k in (20, 50):
        idx, dist = rerank(d, storms, env_q, env_db, k, 0.0, n_cand=30)  # small pool: forces the extension
        i2, d2 = knn_neighbors(q, db, storms, k)
        assert np.array_equal(idx, i2)
        assert np.allclose(dist, d2)


def test_w_positive_uses_env_and_one_per_storm():
    db, q, storms, env_db, env_q = data(1)
    d = torch.cdist(torch.as_tensor(q), torch.as_tensor(db)).numpy()
    idx, _ = rerank(d, storms, env_q, env_db, 20, 1.0)
    assert all(len(set(storms[r])) == 20 for r in idx)
    assert np.isfinite(env_db[idx.ravel()]).all()  # windows without predictors are never used when w > 0
    idx0, _ = rerank(d, storms, env_q, env_db, 20, 0.0)
    assert not np.array_equal(idx, idx0)
