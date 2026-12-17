"""Retrieval databases for the final test run (configs/final_config.yaml, retrieval): prepared, not yet run on test.

  "train"        the main row: the 2017-2022 train windows, as validated
  "train+val"    the clearly labelled "operational" row, run alongside at test time: the train windows plus all
                 1,431 filtered 2023 validation windows (labels known before 2024), embedded with the same pinned
                 checkpoint. Retrieval, k = 50, IDW and the 0.115 RI threshold are unchanged; the row was not
                 validated (the validation windows cannot be both database and query).

Both use storm-deduplicated kNN (one neighbour per storm), so a 2023 storm contributes at most one analog.
"""
from __future__ import annotations

import numpy as np

from tc_analogs import v2b_metrics as M
from tc_analogs.v2_metrics import knn_neighbors

KINDS = ("train", "train+val")


def database(run, TR, VA, kind="train"):
    """{'emb', 'storm', 'I', 'dI', 'source'} for `kind`. run: a result.npz dict with tr_emb and val_emb (rows
    aligned with TR and VA, the train and filtered-validation tables)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    parts = [(run["tr_emb"], TR, "train")] + ([(run["val_emb"], VA, "val")] if kind == "train+val" else [])
    for emb, tab, name in parts:
        if len(emb) != len(tab["storm"]):
            raise ValueError(f"{name}: {len(emb)} embeddings for {len(tab['storm'])} windows")
    if kind == "train+val" and set(TR["storm"]) & set(VA["storm"]):
        raise ValueError("train and val share a storm")
    return {"emb": np.concatenate([p[0] for p in parts]),
            "storm": np.concatenate([np.asarray(p[1]["storm"]) for p in parts]),
            "I": np.concatenate([np.asarray(p[1]["I"], float) for p in parts]),
            "dI": np.concatenate([np.asarray(p[1]["dI"], float) for p in parts]),
            "source": np.concatenate([np.full(len(p[0]), p[2]) for p in parts])}


def forecast(query_emb, db, k=50, weighting="idw"):
    """Frozen-configuration products for each query: dI24, I_t, p_ri, top3 (database rows), plus the share of
    neighbours that come from the validation part of the database."""
    idx, dist = knn_neighbors(query_emb, db["emb"], db["storm"], k)
    out = M.weighted_products(idx, dist, db["I"], db["dI"], k, weighting)
    out["frac_val_neighbours"] = (db["source"][idx] == "val").mean(1)
    return out
