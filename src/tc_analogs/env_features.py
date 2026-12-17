"""The env v1 feature tables (tc_analogs.env_v1), as a reusable function: train/validation window tables,
environment + 12 h history (`base`) and + SHIPS IR (`full`) predictors, the rows with complete predictors, and the
re-ranked PDAL analog products (train leave-storm-out, validation from train). Same code path as env_v1.main, so
the 546 validation windows and every number in env_analogs_v1.md are reproduced (checked by callers)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from tc_analogs import environment as E
from tc_analogs import v2, v3
from tc_analogs.env_v0 import image_distances
from tc_analogs.env_v1 import ANALOG_COLS, GRID, K, W, analog_products, tuned  # noqa: F401 (re-exported)
from tc_analogs.paths import CONFIGS, PATHS
from tc_analogs.v2b_report import load


def tables():
    T = np.load(v2.OUT / "tables.npz", allow_pickle=False)
    TR = {k[3:]: T[k] for k in T.files if k.startswith("tr_")}
    VA = {k[3:]: T[k] for k in T.files if k.startswith("va_")}
    for D in (TR, VA):
        if any(int(s[-4:]) > 2023 for s in D["storm"]):
            raise ValueError("a 2024+ storm in the window tables")
    return TR, VA


def build():
    TR, VA = tables()
    cases = E.load(range(2017, 2024))
    env_t, ir_t = E.predictors(cases, "COHC"), E.ir_predictors(cases)
    X = {s: E.match(D["storm"], D["time"], env_t) for s, D in (("tr", TR), ("va", VA))}
    IR = {s: E.match(D["storm"], D["time"], ir_t, columns=E.IR_PREDICTORS) for s, D in (("tr", TR), ("va", VA))}
    H = load(PATHS.exports / "env_v0" / "hist12.npz")
    base = {s: np.column_stack([X[s], D["I"], D["I"] - H[s]]) for s, D in (("tr", TR), ("va", VA))}
    full = {s: np.column_stack([base[s], IR[s]]) for s in ("tr", "va")}
    tr_rows = np.flatnonzero(np.isfinite(full["tr"]).all(1))
    ev = VA["eval"].astype(bool)
    va_rows = np.flatnonzero(ev & np.isfinite(full["va"]).all(1))
    env_ok = np.isfinite(X["tr"]).all(1)
    mu, sd = X["tr"][env_ok].mean(0), X["tr"][env_ok].std(0)
    Z = {s: (X[s] - mu) / sd for s in ("tr", "va")}
    first = pd.read_csv(CONFIGS / "analog_storms.csv").set_index("atcf_id")["first_fix"]
    storms = VA["storm"][va_rows]
    age = ((pd.to_datetime(pd.Series(VA["time"][va_rows]), utc=True)
            - pd.to_datetime(first.reindex(storms).to_numpy(), utc=True)).dt.total_seconds() / 3600).to_numpy()
    return dict(TR=TR, VA=VA, X=X, IR=IR, H=H, base=base, full=full, tr_rows=tr_rows, va_rows=va_rows, Z=Z,
                age=age, cases=cases)


def pdalrr_products(F, seeds=v3.SEEDS):
    """[(train products [len(tr_rows), 4], validation products [len(va_rows), 4])] per pinned PDAL seed."""
    TR, VA, Z, tr_rows, va_rows = F["TR"], F["VA"], F["Z"], F["tr_rows"], F["va_rows"]
    out = []
    for s in seeds:
        r = load(v3.run_dir("base", s) / "result.npz")
        tr_e, va_e = r["tr_emb"], r["val_emb"]
        q = torch.as_tensor(tr_e[tr_rows], dtype=torch.float32)
        d_tr = torch.cdist(q, torch.as_tensor(tr_e, dtype=torch.float32)).numpy()
        a_tr, _ = analog_products(d_tr, TR["storm"][tr_rows], TR["storm"], Z["tr"][tr_rows], Z["tr"],
                                  TR["I"], TR["dI"], W, leave_storm_out=True)
        d_va = image_distances(va_e, tr_e, va_rows)
        a_va, _ = analog_products(d_va, VA["storm"][va_rows], TR["storm"], Z["va"][va_rows], Z["tr"],
                                  TR["I"], TR["dI"], W, leave_storm_out=False)
        out.append((a_tr, a_va))
    return out


def groups(y, age):
    from tc_analogs.v2_metrics import RI_KT
    return {"all": np.ones(len(y), bool), "intensifying": y > 5, "young": age < 48, "ri": y >= RI_KT}
