"""Environment-aware analogs v1: do image analogs add value beyond environment and SHIPS's own IR predictors?

Validation only; the 2024-2025 test years are never read (environment.parse refuses them). Rule: env_v1_rule.md.
Arms (same validation eval windows: complete environment, complete SHIPS IR (IR00) and 12 h history):
  persistence, env GBT, SHIPS-IR GBT, env + analogs, SHIPS-IR + analogs (analogs: environment-re-ranked PDAL, k = 50,
  w = 0.25, and MSE features, k = 50, image distance only), and the re-ranked PDAL analogs alone.
Analog products used as GBT inputs: ΔI24, P(RI), nowcast I_t, mean image distance to the top k. Training windows
get them LEAVE-STORM-OUT (own storm excluded from the neighbours; tested), validation windows retrieve from train.
GBTs: histogram gradient boosting, tuned by grouped-by-storm 5-fold CV on train only over one small grid,
identically for every arm (regressor scored by MAE, classifier by Brier); per seed for the analog arms.
Writes <exports>/env_v1/results.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

from tc_analogs import environment as E
from tc_analogs import v2, v3
from tc_analogs import v2b_metrics as M
from tc_analogs.env_v0 import compare, image_distances, rerank
from tc_analogs.paths import CONFIGS, PATHS
from tc_analogs.v2_metrics import RI_KT
from tc_analogs.v2b_report import load

OUT = PATHS.exports / "env_v1"
K, W = 50, 0.25
GRID = {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [15, 31], "max_iter": [150, 400]}
ANALOG_COLS = ("analog_dI24", "analog_p_ri", "analog_I_t", "analog_mean_dist")


def analog_products(d_img, q_storms, db_storms, env_q, env_db, db_I, db_dI, w, leave_storm_out):
    """[Q, 4] analog inputs (ΔI24, P(RI), nowcast, mean image distance of the kept top K). With leave_storm_out,
    every database window of the query's own storm is excluded before ranking."""
    d = np.array(d_img, dtype=np.float32, copy=True)
    if leave_storm_out:
        d[np.asarray(q_storms)[:, None] == np.asarray(db_storms)[None, :]] = np.inf
    idx, dist = rerank(d, db_storms, env_q, env_db, K, w)
    if leave_storm_out and (np.asarray(db_storms)[idx] == np.asarray(q_storms)[:, None]).any():
        raise AssertionError("a query retrieved its own storm")
    p = M.weighted_products(idx, dist, db_I, db_dI, K, "idw")
    return np.column_stack([p["dI24"], p["p_ri"], p["I_t"], np.take_along_axis(d, idx, 1).mean(1)]), idx


def tuned(kind, X, y, groups, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.model_selection import GridSearchCV, GroupKFold

    est = (HistGradientBoostingRegressor(random_state=seed) if kind == "reg"
           else HistGradientBoostingClassifier(random_state=seed))
    gs = GridSearchCV(est, GRID, cv=GroupKFold(5), n_jobs=1,
                      scoring="neg_mean_absolute_error" if kind == "reg" else "neg_brier_score")
    gs.fit(X, y, groups=groups)
    return gs.best_estimator_, gs.best_params_


def main():
    from sklearn.inspection import permutation_importance

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(parents=True, exist_ok=True)
    T = np.load(v2.OUT / "tables.npz", allow_pickle=False)
    TR = {k[3:]: T[k] for k in T.files if k.startswith("tr_")}
    VA = {k[3:]: T[k] for k in T.files if k.startswith("va_")}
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
    res = {"n_train_rows": int(len(tr_rows)), "n_eval": int(len(va_rows)), "eval_eligible": int(ev.sum()),
           "eval_dropped_missing_ir": int((ev & np.isfinite(base["va"]).all(1) & ~np.isfinite(IR["va"]).all(1)).sum()),
           "ir_time_hhmm_values_val": sorted(set(cases.loc[cases["time"].dt.year == 2023, "ir_time_hhmm"]
                                                 .dropna().astype(int).tolist()))[:20],
           "ir_fields": {f"IR00 item {i}": n for i, (n, _) in E.IR_ITEMS.items()}}
    env_ok = np.isfinite(X["tr"]).all(1)
    mu, sd = X["tr"][env_ok].mean(0), X["tr"][env_ok].std(0)
    Z = {s: (X[s] - mu) / sd for s in ("tr", "va")}

    # analog products: PDAL re-ranked (w = W) and MSE features (w = 0); train leave-storm-out, validation from train
    seeds = {"pdalrr": ([(r["tr_emb"], r["val_emb"]) for r in (load(v3.run_dir("base", s) / "result.npz")
                                                                for s in v3.SEEDS)], W),
             "mse": ([(f["tr"], f["va"]) for f in (load(v3.OUT / "mse_knn" / f"features_s{i}.npz")
                                                   for i in range(3))], 0.0)}
    A = {}
    for name, (embs, w) in seeds.items():
        A[name] = []
        for tr_e, va_e in embs:
            q = torch.as_tensor(tr_e[tr_rows], dtype=torch.float32)
            d_tr = torch.cdist(q, torch.as_tensor(tr_e, dtype=torch.float32)).numpy()
            a_tr, _ = analog_products(d_tr, TR["storm"][tr_rows], TR["storm"], Z["tr"][tr_rows], Z["tr"],
                                      TR["I"], TR["dI"], w, leave_storm_out=True)
            d_va = image_distances(va_e, tr_e, va_rows)
            a_va, _ = analog_products(d_va, VA["storm"][va_rows], TR["storm"], Z["va"][va_rows], Z["tr"],
                                      TR["I"], TR["dI"], w, leave_storm_out=False)
            A[name].append((a_tr, a_va))
        print(f"analog products {name} done", flush=True)

    y_tr, g_tr = TR["dI"][tr_rows], TR["storm"][tr_rows]
    y_va = VA["dI"][va_rows]
    feats = {"env": (base["tr"][tr_rows], base["va"][va_rows]), "shipsir": (full["tr"][tr_rows], full["va"][va_rows])}
    arms, params, importances = {}, {}, {}

    def fit(name, Xtr, Xva, seed=0, cols=None):
        reg, preg = tuned("reg", Xtr, y_tr, g_tr, seed)
        clf, pclf = tuned("clf", Xtr, y_tr >= RI_KT, g_tr, seed)
        params.setdefault(name, []).append({"reg": preg, "clf": pclf})
        out = {"dI24": reg.predict(Xva), "p_ri": clf.predict_proba(Xva)[:, 1]}
        if cols is not None:  # permutation importance of the analog inputs, on validation, by MAE
            pi = permutation_importance(reg, Xva, y_va, scoring="neg_mean_absolute_error", n_repeats=20,
                                        random_state=0)
            importances.setdefault(name, []).append({c: float(pi.importances_mean[i]) for c, i in cols.items()})
        return out

    for fname, (Xtr, Xva) in feats.items():
        arms[fname] = [fit(fname, Xtr, Xva)]
        print(f"{fname} done {params[fname]}", flush=True)
        for aname in ("pdalrr", "mse"):
            key = f"{fname}+{aname}"
            arms[key] = []
            for s, (a_tr, a_va) in enumerate(A[aname]):
                n0 = Xtr.shape[1]
                cols = {c: n0 + i for i, c in enumerate(ANALOG_COLS)}
                arms[key].append(fit(key, np.column_stack([Xtr, a_tr]), np.column_stack([Xva, a_va]), s, cols))
            print(f"{key} done", flush=True)
    arms["analogs_pdalrr"] = [{"dI24": a_va[:, 0], "p_ri": a_va[:, 1]} for _, a_va in A["pdalrr"]]
    arms["persistence"] = [{"dI24": np.zeros(len(va_rows)), "p_ri": np.zeros(len(va_rows))}]

    import pandas as pd
    first = pd.read_csv(CONFIGS / "analog_storms.csv").set_index("atcf_id")["first_fix"]
    storms = VA["storm"][va_rows]
    age = ((pd.to_datetime(pd.Series(VA["time"][va_rows]), utc=True)
            - pd.to_datetime(first.reindex(storms).to_numpy(), utc=True)).dt.total_seconds() / 3600).to_numpy()
    groups = {"all": np.ones(len(y_va), bool), "intensifying": y_va > 5, "young": age < 48, "ri": y_va >= RI_KT}
    res["groups_n"] = {g: int(m.sum()) for g, m in groups.items()}
    c = compare(arms, ("env", "shipsir"), storms, y_va, groups, own_ci=tuple(arms))
    res["point"], res["ci"] = c["point"], c["ci"]
    pairs = {"env+pdalrr": "env", "env+mse": "env", "shipsir+pdalrr": "shipsir", "shipsir+mse": "shipsir"}
    res["diff"] = {f"{a}-{b}": c["diff"][f"{a}-{b}"] for a, b in pairs.items()}
    res["diff"]["analogs_pdalrr-shipsir"] = c["diff"]["analogs_pdalrr-shipsir"]
    res["diff"]["analogs_pdalrr-env"] = c["diff"]["analogs_pdalrr-env"]
    res["params"], res["importance"] = params, {k: {c_: float(np.mean([d[c_] for d in v])) for c_ in v[0]}
                                                for k, v in importances.items()}
    json.dump(res, open(OUT / "results.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist")
              else (int(o) if isinstance(o, np.integer) else float(o)))
    for a, p in res["point"].items():
        print(a, {m: round(x, 3) for m, x in p.items()})
    for k, d in res["diff"].items():
        print(k, {m: [round(x, 3) for x in v] for m, v in d.items()})
    print("importance", res["importance"])


if __name__ == "__main__":
    main()
