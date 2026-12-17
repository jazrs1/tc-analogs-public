"""Environment-aware analogs, version 0 (validation only; no training of image networks; test years never read).

1. Coverage: SHIPS predictors at t (tc_analogs.environment) for train and validation windows, per basin and year.
2. Environment-only baselines ("SHIPS-lite"): ΔI24 and P(RI) from the 6 predictors + best-track I_t + the last 12 h
   intensity change, fitted on train windows with complete predictors:
     env_lin  linear regression (ΔI24) + logistic regression (RI), standardized inputs
     env_gbt  histogram gradient-boosted trees (regressor + classifier), fixed settings, not tuned
3. Design (a), re-ranking (no training): for PDAL embeddings and MSE features (3 seeds each), candidate analogs are
   the top N = 200 train windows by image distance, extended until they hold k distinct storms; ranked by
   d_img + w * d_env (d_env: Euclidean distance of the predictors standardized with train statistics); the
   nearest window per storm is kept, top k, inverse-distance weights on the combined distance.
   - w = 0 ranks by image distance over the full train database, so it reproduces the current products exactly.
   - w > 0 can only rank train windows with complete predictors (synoptic anchors); the reference row "w = 0,
     env-complete database" separates that database change from the effect of the environment.
4. Evaluation: validation eval-eligible windows with complete predictors and a 12 h history, the SAME windows for
   every arm; ΔI24 MAE overall, on intensifying (ΔI24 > 5 kt), young (< 48 h since the first best-track fix) and
   RI windows; RI Brier and ROC-AUC; 95% storm-bootstrap CIs (1,000, seed 0), paired.
Writes <exports>/env_v0/results.json and prints the tables.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import torch

from tc_analogs import environment as E
from tc_analogs import v2, v3
from tc_analogs import v2b_metrics as M
from tc_analogs.paths import CONFIGS, PATHS
from tc_analogs.v2_metrics import RI_KT, trend_12h
from tc_analogs.v2b_report import load

OUT = PATHS.exports / "env_v0"
N_CAND, KS, WS = 200, (20, 50), (0.0, 0.25, 0.5, 1.0, 2.0)
B = 1000


# ---- coverage --------------------------------------------------------------------------------------------------

def coverage(T, X, ok_hist=None):
    rows = []
    for split in ("tr", "va"):
        st, ev, x = T[f"{split}_storm"], T[f"{split}_eval"].astype(bool), X[split]
        comp = np.isfinite(x).all(1)
        yr = np.array([int(s[-4:]) for s in st])
        for b in ("AL", "EP"):
            for y in sorted(set(yr)):
                m = (np.char.startswith(st.astype(str), b)) & (yr == y)
                if not m.any():
                    continue
                rows.append({"split": "train" if split == "tr" else "val", "basin": b, "year": int(y),
                             "windows": int(m.sum()), "complete_all": float(comp[m].mean()),
                             "eval": int((m & ev).sum()),
                             "complete_eval": float(comp[m & ev].mean()) if (m & ev).any() else float("nan")})
    return rows


# ---- re-ranking ----------------------------------------------------------------------------------------------

def rerank(d_img, db_storm, env_q, env_db, k, w, n_cand=N_CAND, weight_by="combined"):
    """Neighbour indices [Q, k] and combined distances. d_img [Q, D] image distances; env_* standardized predictors
    (NaN rows allowed in the database: excluded when w > 0). w = 0 ranks by image distance alone."""
    _, code = np.unique(np.asarray(db_storm), return_inverse=True)
    env_ok = np.isfinite(env_db).all(1)
    idx = np.empty((len(d_img), k), dtype=np.int64)
    dist = np.empty((len(d_img), k))
    for q in range(len(d_img)):
        order = np.argsort(d_img[q], kind="stable")
        if w > 0:
            order = order[env_ok[order]]
        # pool: the top n_cand windows, extended until it holds k distinct storms
        seen = np.zeros(code.max() + 1, bool)
        n_distinct, n_need = 0, len(order)
        for i, j in enumerate(order):
            if not seen[code[j]]:
                seen[code[j]] = True
                n_distinct += 1
                if n_distinct == k:
                    n_need = i + 1
                    break
        pool = order[:max(n_cand, n_need)]
        comb = d_img[q, pool].astype(np.float64)
        if w > 0:
            comb = comb + w * np.sqrt(((env_db[pool] - env_q[q]) ** 2).sum(1))
        o = np.argsort(comb, kind="stable")
        _, first = np.unique(code[pool[o]], return_index=True)
        keep = o[np.sort(first)][:k]
        if len(keep) < k:
            raise ValueError(f"query {q}: only {len(keep)} distinct storms in the candidate pool")
        idx[q] = pool[keep]
        dist[q] = comb[keep] if weight_by == "combined" else d_img[q, pool[keep]]
    return idx, dist


def image_distances(va_emb, tr_emb, rows):
    """Image distances [len(rows), D] computed exactly as v2_metrics.knn_neighbors does for the stored products
    (all validation queries, same device, chunks of 512), then the requested rows."""
    q = torch.as_tensor(va_emb, dtype=torch.float32)
    if torch.cuda.is_available():
        q = q.cuda()
    db = torch.as_tensor(tr_emb, dtype=torch.float32, device=q.device)
    d = np.concatenate([torch.cdist(q[i:i + 512], db).cpu().numpy() for i in range(0, len(q), 512)])
    return d[rows]


# ---- metrics ---------------------------------------------------------------------------------------------------

def per_window(runs, y_dI):
    """Seed-mean absolute ΔI24 error and squared RI error per window (MAE and Brier are linear in these)."""
    ae = np.mean([np.abs(r["dI24"] - y_dI) for r in runs], 0)
    se = np.mean([(r["p_ri"] - (y_dI >= RI_KT)) ** 2 for r in runs], 0)
    return ae, se


def auc_mean(runs, y, ix):
    return float(np.mean([M.roc_auc(r["p_ri"][ix], y[ix]) for r in runs]))


def compare(arms, ref_keys, storms, y_dI, groups, own_ci=()):
    """Point metrics per arm and paired CIs of (arm - ref) for ΔI24 MAE per group, Brier and AUC (overall)."""
    boots = M.storm_bootstrap(storms, n=B, seed=0)
    y = y_dI >= RI_KT
    pw = {a: per_window(r, y_dI) for a, r in arms.items()}
    res = {"point": {}, "diff": {}}
    res["ci"] = {}
    for a, runs in arms.items():
        ae, se = pw[a]
        res["point"][a] = {**{f"mae_{g}": float(ae[m].mean()) for g, m in groups.items()},
                           "brier": float(se.mean()), "auc": auc_mean(runs, y, np.arange(len(y)))}
        if a in own_ci:
            res["ci"][a] = {**{f"mae_{g}": M.ci([ae[b[m[b]]].mean() if m[b].any() else np.nan for b in boots])[:2]
                               for g, m in groups.items()},
                            "brier": M.ci([se[b].mean() for b in boots])[:2],
                            "auc": M.ci([auc_mean(runs, y, b) for b in boots])[:2]}
    for a in arms:
        for ref in ref_keys:
            if a == ref:
                continue
            d = {}
            for g, m in groups.items():
                diff = pw[a][0] - pw[ref][0]
                vals = []
                for b in boots:
                    bm = b[m[b]]
                    vals.append(diff[bm].mean() if len(bm) else np.nan)
                d[f"mae_{g}"] = M.ci(vals)[:2]
            ds = pw[a][1] - pw[ref][1]
            d["brier"] = M.ci([ds[b].mean() for b in boots])[:2]
            d["auc"] = M.ci([auc_mean(arms[a], y, b) - auc_mean(arms[ref], y, b) for b in boots])[:2]
            res["diff"][f"{a}-{ref}"] = d
    return res


# ---- main ------------------------------------------------------------------------------------------------------

def hist12(storms, times):
    I12 = np.full(len(storms), np.nan)
    for s in np.unique(storms):
        m = storms == s
        I12[m] = v2.best_track_intensity(s, pd.to_datetime(pd.Series(times[m]), utc=True) - pd.Timedelta(hours=12))
    return I12


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(parents=True, exist_ok=True)
    T = np.load(v2.OUT / "tables.npz", allow_pickle=False)
    TR = {k[3:]: T[k] for k in T.files if k.startswith("tr_")}
    VA = {k[3:]: T[k] for k in T.files if k.startswith("va_")}
    cases = E.load(range(2017, 2024))
    tab, tab_n = E.predictors(cases, "COHC"), E.predictors(cases, "NOHC")
    X = {"tr": E.match(TR["storm"], TR["time"], tab), "va": E.match(VA["storm"], VA["time"], tab)}
    Xn = {"tr": E.match(TR["storm"], TR["time"], tab_n), "va": E.match(VA["storm"], VA["time"], tab_n)}
    res = {"coverage": coverage(T, X), "coverage_nohc": coverage(T, Xn)}

    # 12 h history and the environment-only feature matrix
    h_path = OUT / "hist12.npz"
    if not h_path.exists():
        np.savez(h_path, tr=hist12(TR["storm"], TR["time"]), va=hist12(VA["storm"], VA["time"]))
    H = load(h_path)
    F = {s: np.column_stack([X[s], D["I"], D["I"] - H[s]]) for s, D in (("tr", TR), ("va", VA))}
    tr_ok = np.isfinite(F["tr"]).all(1)
    ev = VA["eval"].astype(bool)
    sel = ev & np.isfinite(F["va"]).all(1)
    has_case = np.isfinite(E.match(VA["storm"], VA["time"], tab.assign(**{c: 0.0 for c in E.PREDICTORS})))[:, 0]
    env_full = np.isfinite(X["va"]).all(1)
    res["eval_windows"] = {"eval": int(ev.sum()), "complete": int(sel.sum()), "train_rows": int(tr_ok.sum()),
                           "dropped_no_ships_case": int((ev & ~has_case).sum()),
                           "dropped_missing_predictor": int((ev & has_case & ~env_full).sum()),
                           "dropped_no_12h_history": int((ev & env_full & ~sel).sum()),
                           "dropped_storms": sorted(set(VA["storm"][ev & ~sel])),
                           "ri_kept": int((sel & (VA["dI"] >= RI_KT)).sum()),
                           "ri_eval": int((ev & (VA["dI"] >= RI_KT)).sum())}
    ytr = TR["dI"][tr_ok]
    lin = make_pipeline(StandardScaler(), LinearRegression()).fit(F["tr"][tr_ok], ytr)
    log = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(F["tr"][tr_ok], ytr >= RI_KT)
    gbr = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(F["tr"][tr_ok], ytr)
    gbc = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(F["tr"][tr_ok],
                                                                                            ytr >= RI_KT)
    fv = F["va"][sel]
    env_arms = {"env_lin": [{"dI24": lin.predict(fv), "p_ri": log.predict_proba(fv)[:, 1]}],
                "env_gbt": [{"dI24": gbr.predict(fv), "p_ri": gbc.predict_proba(fv)[:, 1]}],
                "persistence": [{"dI24": np.zeros(sel.sum()), "p_ri": np.zeros(sel.sum())}]}

    # embeddings: PDAL (stored) and MSE features (v3_mse_knn), train and validation
    env_complete = np.isfinite(X["tr"]).all(1)  # standardization: train windows with complete predictors
    mu, sd = X["tr"][env_complete].mean(0), X["tr"][env_complete].std(0)
    Z = {s: (X[s] - mu) / sd for s in ("tr", "va")}
    embs = {"pdal": [(r["tr_emb"], r["val_emb"]) for r in (load(v3.run_dir("base", s) / "result.npz")
                                                          for s in v3.SEEDS)],
            "mse_features": [(f["tr"], f["va"]) for f in (load(v3.OUT / "mse_knn" / f"features_s{i}.npz")
                                                         for i in range(3))]}
    va_idx = np.flatnonzero(sel)
    storms, y_dI = VA["storm"][sel], VA["dI"][sel]
    first = pd.read_csv(CONFIGS / "analog_storms.csv").set_index("atcf_id")["first_fix"]
    age = ((pd.to_datetime(pd.Series(VA["time"][sel]), utc=True)
            - pd.to_datetime(first.reindex(storms).to_numpy(), utc=True)).dt.total_seconds() / 3600).to_numpy()
    groups = {"all": np.ones(len(y_dI), bool), "intensifying": y_dI > 5, "young": age < 48, "ri": y_dI >= RI_KT}
    res["groups_n"] = {g: int(m.sum()) for g, m in groups.items()}
    grid, check = {}, {}
    nopot = [i for i, c in enumerate(E.PREDICTORS) if c != "pot"]
    dists = {name: [image_distances(va_e, tr_e, va_idx) for tr_e, va_e in seeds] for name, seeds in embs.items()}
    cells = [(n, k, w, "env6", "combined") for n in embs for k in KS for w in (*WS, "w0_envdb")]
    cells += [(n, 50, w, "env5_nopot", "combined") for n in embs for w in WS[1:]]
    cells += [("pdal", 50, w, "env6", "image") for w in WS[1:]]
    for name, k, w, envset, wb in cells:
        zt, zq = (Z["tr"], Z["va"][va_idx]) if envset == "env6" else (Z["tr"][:, nopot], Z["va"][va_idx][:, nopot])
        runs = []
        for d in dists[name]:
            if w == "w0_envdb":
                d = np.where(np.isfinite(Z["tr"]).all(1)[None, :], d, np.inf)
                ww = 0.0
            else:
                ww = w
            idx, dist = rerank(d, TR["storm"], zq, zt, k, ww, weight_by=wb)
            runs.append(M.weighted_products(idx, dist, TR["I"], TR["dI"], k, "idw"))
        grid[(name, k, w, envset, wb)] = runs
        if w == 0.0 and k == 50 and envset == "env6":  # w = 0 must reproduce the current products exactly
            from tc_analogs.v2b_report import neighbours
            ref = []
            for tr_e, va_e in embs[name]:
                i2, d2 = neighbours(va_e, tr_e, TR)
                ref.append(M.weighted_products(i2, d2, TR["I"], TR["dI"], 50, "idw")["dI24"][va_idx])
            check[name] = float(max(np.abs(r["dI24"] - rr).max() for r, rr in zip(runs, ref)))
    res["w0_reproduction_maxdiff"] = check

    out = {}
    for (name, k, w, envset, wb), runs in grid.items():
        arms = {"cand": runs, "w0": grid[(name, k, 0.0, "env6", "combined")],
                "w0_envdb": grid[(name, k, "w0_envdb", "env6", "combined")], **env_arms}
        first_cell = (name, k, w, envset, wb) == ("pdal", 50, 0.0, "env6", "combined")
        c = compare(arms, ("w0", "w0_envdb", "env_lin", "env_gbt"), storms, y_dI, groups,
                    own_ci=("cand", *env_arms) if first_cell else ("cand",))
        out[f"{name}|k{k}|w{w}|{envset}|{wb}"] = {
            "point": c["point"]["cand"], "ci": c["ci"]["cand"], "vs_w0": c["diff"].get("cand-w0"),
            "vs_w0_envdb": c["diff"].get("cand-w0_envdb"), "vs_env_lin": c["diff"]["cand-env_lin"],
            "vs_env_gbt": c["diff"]["cand-env_gbt"]}
        if first_cell:
            res["env_points"] = {a: c["point"][a] for a in env_arms}
            res["env_ci"] = {a: c["ci"][a] for a in env_arms}
    res["grid"] = out
    json.dump(res, open(OUT / "results.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist")
              else float(o))
    print(json.dumps({k: res[k] for k in ("eval_windows", "groups_n", "w0_reproduction_maxdiff", "env_points")},
                     indent=1, default=float))
    for key, v in out.items():
        p = v["point"]
        print(key, {m: round(x, 3) for m, x in p.items()},
              "vs_w0 all", None if v["vs_w0"] is None else [round(x, 2) for x in v["vs_w0"]["mae_all"]])


if __name__ == "__main__":
    main()
