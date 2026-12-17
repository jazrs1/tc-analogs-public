"""Does PDAL matter? Validation-only comparison against retrieval from the tuned MSE network's own features.

No training; the 2024-2025 test split is never read.
  mse_knn   the 3 tuned MSE regression checkpoints (the pinned mse_baseline set): penultimate-layer features (the
            256-d ReLU output of the head, before its final linear layer), L2-normalized, for the train and
            validation windows; then exactly the frozen retrieval: k = 50, inverse-distance weights, one window per
            storm, train-only database -> dI24, nowcast, P(RI).
  pdal      the frozen PDAL + kNN product (pinned checkpoints, stored embeddings).
Metrics on the 568 eval-eligible windows, seed mean; storm-bootstrap 95% CIs (1,000, seed 0) on PDAL - mse_knn
(paired by seed). Also the Spearman correlation between embedding distance and label distance over all pairs of
eval windows, label = (z(I_t), z(dI24)) with train statistics (the PDAL label, lambda = 1), for PDAL, MSE features
and frozen ImageNet features (raw, as used by that arm).
Writes <exports>/pdal_v3/mse_knn/{results.json, features_s<seed>.npz}.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch
import torch.nn as nn
import yaml

from tc_analogs import v1, v2, v2b, v3
from tc_analogs import v2b_metrics as M
from tc_analogs.analog import normalize_input
from tc_analogs.paths import CONFIGS, PATHS
from tc_analogs.v2_metrics import RI_KT, Standardizer
from tc_analogs.v2b_report import arm_table, load, neighbours

OUT = v3.OUT / "mse_knn"


class Penultimate(nn.Module):
    """RegressionRI up to the head's ReLU: 256-d features, L2-normalized."""

    def __init__(self, net):
        super().__init__()
        self.backbone, self.hidden = net.backbone, net.head[:2]

    def forward(self, x):
        z = self.hidden(self.backbone(normalize_input(x)))
        return z / z.norm(dim=1, keepdim=True).clamp_min(1e-8)


def rankdata(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def spearman_pairs(emb, label):
    """Spearman correlation of pairwise embedding distance with pairwise label distance (all pairs, i < j).
    Ties in the label distance get ordinal ranks; with continuous distances this is negligible."""
    e, y = torch.as_tensor(emb, dtype=torch.float64), torch.as_tensor(label, dtype=torch.float64)
    iu = torch.triu_indices(len(e), len(e), 1)
    de, dy = torch.cdist(e, e)[iu[0], iu[1]].numpy(), torch.cdist(y, y)[iu[0], iu[1]].numpy()
    return float(np.corrcoef(rankdata(de), rankdata(dy))[0, 1])


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((CONFIGS / "final_config.yaml").read_text())
    T = np.load(v2.OUT / "tables.npz", allow_pickle=False)
    TR = {k[3:]: T[k] for k in T.files if k.startswith("tr_")}
    VA = {k[3:]: T[k] for k in T.files if k.startswith("va_")}
    ev = VA["eval"].astype(bool)
    base_rate = float((TR["dI"] >= RI_KT).mean())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = OUT / "events.log"
    tr_ids, va_ids = v1.splits()
    tr_ds, va_ds = None, None
    feats = []
    for i, c in enumerate(cfg["checkpoints"]["mse_baseline"]):
        path = OUT / f"features_s{i}.npz"
        if not path.exists():
            if tr_ds is None:
                tr_ds, va_ds = v1.dataset(tr_ids), v1.dataset(va_ids)
            net = v2.RegressionRI()
            net.load_state_dict(torch.load(PATHS.exports / "pdal_v2b" / c["path"], map_location="cpu"))
            m = Penultimate(net).to(device).to(memory_format=torch.channels_last)
            np.savez(path, tr=v1.forward_all(m, v1.loader(tr_ds), device, log),
                     va=v1.forward_all(m, v1.loader(va_ds), device, log))
            del m, net
            print(f"features seed {i} done", flush=True)
        feats.append(load(path))
    if tr_ds is not None and len(v2.table(va_ds)["storm"]) != len(VA["storm"]):
        raise SystemExit("validation windows differ from tables.npz")

    def prods(va_emb, tr_emb, k=v3.K_REPORT):
        idx, dist = neighbours(va_emb, tr_emb, TR)
        return M.weighted_products(idx, dist, TR["I"], TR["dI"], k, "idw")

    def sub(r):
        return {k: np.asarray(r[k])[ev] for k in ("dI24", "p_ri", "I_t")}

    pdal_runs = [load(v3.run_dir("base", s) / "result.npz") for s in v3.SEEDS]
    arms = {"pdal": [sub(prods(r["val_emb"], r["tr_emb"])) for r in pdal_runs],
            "mse_knn": [sub(prods(f["va"], f["tr"])) for f in feats]}
    mse_head = [load(v2b.OUT / v2b.job_name("mse", 3e-4, s) / "result.npz") for s in v3.SEEDS]
    arms["mse"] = [sub(r) for r in mse_head]
    t = arm_table(arms, VA["storm"][ev], VA["dI"][ev], VA["I"][ev], base_rate, diffs=("mse_knn", "mse"))

    # retrieval vs direct regression with the same network, and both retrievals vs untrained features
    arms2 = {"pdal": arms["mse_knn"], "mse": arms["mse"], "frozen_raw": [sub(load(v2.OUT / "frozen" / "result.npz"))],
             "pdal_emb": arms["pdal"]}
    t2 = arm_table(arms2, VA["storm"][ev], VA["dI"][ev], VA["I"][ev], base_rate, diffs=("mse", "frozen_raw"))
    t3 = arm_table({"pdal": arms["pdal"], "frozen_raw": arms2["frozen_raw"]}, VA["storm"][ev], VA["dI"][ev],
                   VA["I"][ev], base_rate, diffs=("frozen_raw",))
    extra = {"mse_knn-mse": {m: t2["diff_ci"]["pdal-mse"][m][:2] for m in ("dI_mae", "now_mae", "brier", "auc")},
             "mse_knn-frozen_raw": {m: t2["diff_ci"]["pdal-frozen_raw"][m][:2] for m in ("dI_mae", "now_mae", "brier", "auc")},
             "pdal-frozen_raw": {m: t3["diff_ci"]["pdal-frozen_raw"][m][:2] for m in ("dI_mae", "now_mae", "brier", "auc")},
             "frozen_point": {m: t2["point"]["frozen_raw"][m][0] for m in ("dI_mae", "now_mae", "brier", "auc")}}
    sI, sD = Standardizer(TR["I"]), Standardizer(TR["dI"])
    label = np.stack([sI.z(VA["I"][ev]), sD.z(VA["dI"][ev])], 1)
    fz = load(v2b.OUT / "frozen" / "result.npz")
    rho = {"pdal": [spearman_pairs(r["val_emb"][ev], label) for r in pdal_runs],
           "mse_features": [spearman_pairs(f["va"][ev], label) for f in feats],
           "frozen_imagenet": [spearman_pairs(fz["val_emb"][ev], label)]}
    res = {"n": t["n"], "n_storms": t["n_storms"], "n_ri": t["n_ri"],
           "point": {a: {m: t["point"][a][m] for m in ("dI_mae", "now_mae", "brier", "auc", "dI_mae_ri")} for a in arms},
           "ci": {a: {m: t["ci"][a][m][:2] for m in ("dI_mae", "now_mae", "brier", "auc")} for a in arms},
           "diff_ci": {k: {m: v[m][:2] for m in ("dI_mae", "now_mae", "brier", "auc")} for k, v in t["diff_ci"].items()},
           "spearman": {k: {"mean": float(np.mean(v)), "per_seed": v} for k, v in rho.items()}, **extra}
    json.dump(res, open(OUT / "results.json", "w"), indent=1, default=float)
    for a in arms:
        p = res["point"][a]
        print(a, {m: round(p[m][0], 4) for m in p})
    for k, d in res["diff_ci"].items():
        print(k, {m: [round(x, 4) for x in v] for m, v in d.items()})
    print({k: extra[k] for k in extra})
    print("spearman", {k: (round(v["mean"], 3), [round(x, 3) for x in v["per_seed"]]) for k, v in res["spearman"].items()})


if __name__ == "__main__":
    main()
