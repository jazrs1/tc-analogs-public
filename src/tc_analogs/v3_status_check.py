"""Sensitivity of the validation results to the t+24 h status filter (no training; the test split is never read).

The frozen rule (decided 2026-11-12): land at t and t+24 h, TS/HU status at the start frame t only (the anchor),
so windows whose storm is TD, LO, EX, etc. at t+24 h are in the training database and the validation set. This
sensitivity check measures what also requiring TS/HU at t+24 h would do, without retraining:
  eval_filter   drop eval windows that are not TS/HU at t+24 h (the database unchanged)
  db_filter     also drop such windows from the train retrieval databases (PDAL and frozen features)
The checkpoints are unchanged, so this is not what a full fix (rebuilding the windows and retraining) would give.

Writes <exports>/pdal_v3/status_check.json and prints a table.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from tc_analogs import v2, v2b, v3
from tc_analogs import v2b_metrics as M
from tc_analogs.paths import PATHS
from tc_analogs.v2_metrics import RI_KT
from tc_analogs.v2b_report import arm_table, load, neighbours

TROPICAL = ("TS", "HU")


def status_t24(storms, times):
    """Status at t+24 h for each (storm, anchor time), from the storm_windows CSVs (carried-forward HURDAT2
    status). Raises if a t+24 h frame is missing (every window has one)."""
    out = np.empty(len(storms), dtype=object)
    for s in np.unique(storms):
        df = pd.read_csv(PATHS.storm_windows / f"{s}.csv")
        secs = pd.to_datetime(df["time"], utc=True).astype("int64").to_numpy() // 10**9
        status = df["status"].astype(str).str.strip().to_numpy()
        ix = np.flatnonzero(storms == s)
        t24 = (pd.to_datetime(pd.Series(times[ix]), utc=True) + pd.Timedelta(hours=24)).astype("int64").to_numpy()
        t24 = t24 // 10**9
        hi = np.minimum(np.searchsorted(secs, t24), len(secs) - 1)  # nearest frame, as StormWindowDataset
        lo = np.maximum(hi - 1, 0)
        rows = np.where(np.abs(secs[lo] - t24) <= np.abs(secs[hi] - t24), lo, hi)
        if (np.abs(secs[rows] - t24) > 300).any():
            raise ValueError(f"{s}: a t+24 h frame is missing")
        out[ix] = status[rows]
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    T = np.load(v2.OUT / "tables.npz", allow_pickle=False)
    TR = {k[3:]: T[k] for k in T.files if k.startswith("tr_")}
    VA = {k[3:]: T[k] for k in T.files if k.startswith("va_")}
    tr_ok = np.isin(status_t24(TR["storm"], TR["time"]), TROPICAL)
    va_ok = np.isin(status_t24(VA["storm"], VA["time"]), TROPICAL)
    ev = VA["eval"].astype(bool)
    base_rate = float((TR["dI"] >= RI_KT).mean())
    B2 = load(v2.OUT / "baselines" / "result.npz")
    TRf = {k: v[tr_ok] for k, v in TR.items()}
    pd_all, pd_f = [], []
    for s in v3.SEEDS:
        run = load(v3.run_dir("base", s) / "result.npz")
        idx, dist = neighbours(run["val_emb"], run["tr_emb"], TR)
        pd_all.append(M.weighted_products(idx, dist, TR["I"], TR["dI"], v3.K_REPORT, "idw"))
        idx, dist = neighbours(run["val_emb"], run["tr_emb"][tr_ok], TRf)
        pd_f.append(M.weighted_products(idx, dist, TRf["I"], TRf["dI"], v3.K_REPORT, "idw"))
    mse = [load(v2b.OUT / v2b.job_name("mse", 3e-4, s) / "result.npz") for s in v3.SEEDS]
    frozen = [load(v2.OUT / "frozen" / "result.npz")]
    fz = load(v2b.OUT / "frozen" / "result.npz")  # raw features of the same frozen network (train and val)
    idx, dist = neighbours(fz["val_emb"], fz["tr_emb"][tr_ok], TRf)
    frozen_f = [M.weighted_products(idx, dist, TRf["I"], TRf["dI"], int(frozen[0]["k"]), "idw")]
    pers = [{"dI24": B2["persistence"], "p_ri": np.zeros(len(VA["dI"])), "I_t": None}]
    res = {"train_windows": int(len(tr_ok)), "train_not_ts_hu_t24": int((~tr_ok).sum()),
           "val_windows": int(len(va_ok)), "val_not_ts_hu_t24": int((~va_ok).sum()),
           "eval_windows": int(ev.sum()), "eval_not_ts_hu_t24": int((ev & ~va_ok).sum()),
           "eval_not_ts_hu_t24_mean_dI": float(VA["dI"][ev & ~va_ok].mean()),
           "eval_not_ts_hu_t24_storms": int(len(set(VA["storm"][ev & ~va_ok])))}
    cases = {"as_built": (ev, pd_all, frozen), "eval_filter": (ev & va_ok, pd_all, frozen),
             "db_filter": (ev & va_ok, pd_f, frozen_f)}
    rows = {}
    for name, (sel, pdal, fzr) in cases.items():
        arms = {"pdal": pdal, "mse": mse, "frozen_raw": fzr, "persistence": pers}
        t = arm_table(arms, VA["storm"], VA["dI"], VA["I"], base_rate, sel=sel,
                      diffs=("mse", "frozen_raw", "persistence"))
        rows[name] = {"n": t["n"], "n_storms": t["n_storms"], "n_ri": t["n_ri"],
                      "point": {a: {m: t["point"][a][m][0] for m in ("dI_mae", "now_mae", "brier", "auc")}
                                for a in arms},
                      "diff_ci": {k: {m: t["diff_ci"][k][m][:2] for m in ("dI_mae", "now_mae", "brier", "auc")}
                                  for k in t["diff_ci"]}}
    res["cases"] = rows
    json.dump(res, open(v3.OUT / "status_check.json", "w"), indent=1, default=float)
    print({k: v for k, v in res.items() if k != "cases"})
    print("| Case | n (storms, RI) | PDAL ΔI24 MAE | MSE | Frozen | Persistence | PDAL − MSE | PDAL − frozen | "
          "PDAL nowcast | PDAL Brier | PDAL AUC |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, r in rows.items():
        p = r["point"]
        d1, d2 = r["diff_ci"]["pdal-mse"]["dI_mae"], r["diff_ci"]["pdal-frozen_raw"]["dI_mae"]
        print(f"| {name} | {r['n']} ({r['n_storms']}, {r['n_ri']}) | {p['pdal']['dI_mae']:.2f} | "
              f"{p['mse']['dI_mae']:.2f} | {p['frozen_raw']['dI_mae']:.2f} | {p['persistence']['dI_mae']:.2f} | "
              f"{p['pdal']['dI_mae'] - p['mse']['dI_mae']:+.2f} [{d1[0]:+.2f}, {d1[1]:+.2f}] | "
              f"{p['pdal']['dI_mae'] - p['frozen_raw']['dI_mae']:+.2f} [{d2[0]:+.2f}, {d2[1]:+.2f}] | "
              f"{p['pdal']['now_mae']:.2f} | {p['pdal']['brier']:.4f} | {p['pdal']['auc']:.3f} |")


if __name__ == "__main__":
    main()
