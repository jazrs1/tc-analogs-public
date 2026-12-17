"""Environment-aware analogs v2: leave-one-season-out CV over 2017-2023 (rule: docs/results/env_v2_rule.md).

Per season S: the PDAL encoder is retrained on the other six seasons (frozen config, seed 0, fixed 12 epochs; see
the rule), the analog database holds the training seasons' windows, training-row analog products are
leave-storm-out, and every GBT is tuned by grouped-by-storm 5-fold CV inside the training seasons on the wider
grid. Held-out eval-eligible windows (complete environment, SHIPS IR and 12 h history) are pooled across folds.
The 2024-2025 test years are never read.
    encoder_job(S)  -> <OUT>/enc_<S>/result.npz (embeddings of every 2017-2023 filtered window)
    fold_job(S)     -> <OUT>/fold_<S>.npz (held-out predictions of every arm, neighbours, settings)
    report()        -> <OUT>/results.json, results_tables.md
"""
from __future__ import annotations

import json

import numpy as np
import torch

from tc_analogs import encoder, v1
from tc_analogs import env_features as EF
from tc_analogs.env_v0 import compare, rerank
from tc_analogs.paths import PATHS
from tc_analogs.v2_metrics import RI_KT
from tc_analogs import v2b_metrics as M

OUT = PATHS.exports / "env_v2"
SEASONS = tuple(range(2017, 2024))
FIXED_EPOCHS = 12
GRID2 = {"learning_rate": [0.01, 0.03, 0.1], "max_iter": [100, 300, 1000], "max_depth": [2, 3, 5]}
N_JOBS = 4
K, W = EF.K, EF.W
ARMS = ("persistence", "env", "shipsir", "env+analogs", "shipsir+analogs", "analogs")


def season(storms):
    return np.array([int(str(s)[-4:]) for s in storms])


def enc_run(S):
    return OUT / f"enc_{S}"


def encoder_job(S, **kw):
    tr_ids, va_ids = v1.splits()
    ids = encoder.assert_years(tr_ids + va_ids)
    train = [i for i in ids if int(i[-4:]) != S]
    return encoder.train_encoder(enc_run(S), train, seed=0, fixed_epochs=FIXED_EPOCHS,
                                 embed={"tr": tr_ids, "va": va_ids}, **kw)


def all_windows():
    """Every 2017-2023 filtered window (train table then validation table, the v2 tables.npz order) with its
    env v1 predictors."""
    F = EF.build()
    TR, VA = F["TR"], F["VA"]
    A = {k: np.concatenate([TR[k], VA[k]]) for k in ("storm", "time", "I", "dI", "eval")}
    A["eval"] = A["eval"].astype(bool)
    A["base"] = np.concatenate([F["base"]["tr"], F["base"]["va"]])
    A["full"] = np.concatenate([F["full"]["tr"], F["full"]["va"]])
    A["X"] = np.concatenate([F["X"]["tr"], F["X"]["va"]])
    A["season"] = season(A["storm"])
    if A["season"].max() > 2023:
        raise ValueError("a 2024+ window")
    return A


def tuned2(kind, X, y, groups):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.model_selection import GridSearchCV, GroupKFold

    common = dict(early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, max_leaf_nodes=None,
                  random_state=0)
    est = HistGradientBoostingRegressor(**common) if kind == "reg" else HistGradientBoostingClassifier(**common)
    gs = GridSearchCV(est, GRID2, cv=GroupKFold(5), n_jobs=N_JOBS,
                      scoring="neg_mean_absolute_error" if kind == "reg" else "neg_brier_score")
    gs.fit(X, y, groups=groups)
    return gs.best_estimator_, gs.best_params_


def embeddings(S, A):
    z = np.load(enc_run(S) / "result.npz", allow_pickle=False)
    st = np.concatenate([z["tr_storm"], z["va_storm"]])
    tm = np.concatenate([z["tr_time"], z["va_time"]])
    if not (np.array_equal(st, A["storm"]) and np.array_equal(tm, A["time"])):
        raise ValueError(f"fold {S}: embedding windows do not match the window tables")
    return np.concatenate([z["emb_tr"], z["emb_va"]]), z


def fold_products(S, A, emb):
    """Rows and analog products for fold S: trn (training rows, leave-storm-out), ho (held-out eval rows)."""
    complete = np.isfinite(A["full"]).all(1)
    db = np.flatnonzero(A["season"] != S)
    trn = np.flatnonzero((A["season"] != S) & complete)
    ho = np.flatnonzero((A["season"] == S) & A["eval"] & complete)
    env_ok = np.isfinite(A["X"][db]).all(1)
    mu, sd = A["X"][db][env_ok].mean(0), A["X"][db][env_ok].std(0)
    Z = (A["X"] - mu) / sd
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    E_db = torch.as_tensor(emb[db], dtype=torch.float32, device=dev)

    def dist(rows):
        q = torch.as_tensor(emb[rows], dtype=torch.float32, device=dev)
        return np.concatenate([torch.cdist(q[i:i + 512], E_db).cpu().numpy() for i in range(0, len(q), 512)])

    a_tr, _ = EF.analog_products(dist(trn), A["storm"][trn], A["storm"][db], Z[trn], Z[db], A["I"][db],
                                 A["dI"][db], W, leave_storm_out=True)
    d_ho = dist(ho)
    a_ho, idx_ho = EF.analog_products(d_ho, A["storm"][ho], A["storm"][db], Z[ho], Z[db], A["I"][db],
                                      A["dI"][db], W, leave_storm_out=False)
    if np.isin(A["season"][db[idx_ho]], [S]).any():
        raise AssertionError("a held-out window retrieved from its own season")
    # combined (re-ranked) distances of the kept neighbours, for the weights (as weighted_products used them)
    _, dist_ho = rerank(d_ho, A["storm"][db], Z[ho], Z[db], K, W)
    return dict(db=db, trn=trn, ho=ho, a_tr=a_tr, a_ho=a_ho, nbr_ho=db[idx_ho], nbr_dist_ho=dist_ho, Z=Z)


def fold_job(S, A=None):
    path = OUT / f"fold_{S}.npz"
    if path.exists():
        print(f"{path} done; skipping", flush=True)
        return
    A = A if A is not None else all_windows()
    emb, _ = embeddings(S, A)
    P = fold_products(S, A, emb)
    trn, ho = P["trn"], P["ho"]
    y_tr, g_tr = A["dI"][trn], A["storm"][trn]
    feats = {"env": (A["base"][trn], A["base"][ho]), "shipsir": (A["full"][trn], A["full"][ho])}
    out, params = {}, {}
    for name, (Xtr, Xho) in feats.items():
        for suffix, (a, b) in (("", (Xtr, Xho)), ("+analogs", (np.column_stack([Xtr, P["a_tr"]]),
                                                               np.column_stack([Xho, P["a_ho"]])))):
            v1.ram_check(f"fold {S} {name}{suffix}", OUT / "events.log")
            reg, pr = tuned2("reg", a, y_tr, g_tr)
            clf, pc = tuned2("clf", a, y_tr >= RI_KT, g_tr)
            out[f"{name}{suffix}_dI24"] = reg.predict(b)
            out[f"{name}{suffix}_p_ri"] = clf.predict_proba(b)[:, 1]
            params[f"{name}{suffix}"] = {"reg": pr, "clf": pc}
            print(f"fold {S}: {name}{suffix} {params[f'{name}{suffix}']}", flush=True)
    out["analogs_dI24"], out["analogs_p_ri"] = P["a_ho"][:, 0], P["a_ho"][:, 1]
    out["persistence_dI24"] = out["persistence_p_ri"] = np.zeros(len(ho))
    np.savez(path, ho=ho, trn=trn, db=P["db"], a_tr=P["a_tr"], a_ho=P["a_ho"], nbr_ho=P["nbr_ho"],
             nbr_dist_ho=P["nbr_dist_ho"], params=json.dumps(params), **out)
    print(f"fold {S}: {len(trn)} training rows, {len(ho)} held-out eval windows", flush=True)


def gate_2023():
    """The rule's implementation gates on fold 2023 (trains on exactly the original train split). Returns
    (ok, details)."""
    import csv

    A = all_windows()
    z = dict(np.load(OUT / "fold_2023.npz", allow_pickle=False))
    y = A["dI"][z["ho"]]
    mae = lambda f: float(np.abs(f - y).mean())  # noqa: E731
    det = {"n_ho": int(len(z["ho"])), "persistence": mae(0 * y), "shipsir": mae(z["shipsir_dI24"]),
           "analogs": mae(z["analogs_dI24"])}
    ref = [float(r["train_loss"]) for r in csv.DictReader(open(EF.v3.run_dir("base", 0) / "log.csv"))][:FIXED_EPOCHS]
    got = [float(r["train_loss"]) for r in csv.DictReader(open(enc_run(2023) / "log.csv"))][:FIXED_EPOCHS]
    det["loss_rel_diff_max"] = float(max(abs(g - r) / abs(r) for g, r in zip(got, ref)))
    det["loss_ref"], det["loss_got"] = ref, got
    ok = (det["n_ho"] == 546 and round(det["persistence"], 2) == 12.87 and det["loss_rel_diff_max"] <= 0.05
          and len(got) == FIXED_EPOCHS and abs(det["shipsir"] - 9.72) <= 0.5 and abs(det["analogs"] - 9.69) <= 1.0)
    return ok, det


def report():
    import pandas as pd

    from tc_analogs.paths import CONFIGS

    A = all_windows()
    folds = {S: dict(np.load(OUT / f"fold_{S}.npz", allow_pickle=False)) for S in SEASONS}
    ho = np.concatenate([folds[S]["ho"] for S in SEASONS])
    arms = {a: [{"dI24": np.concatenate([folds[S][f"{a}_dI24"] for S in SEASONS]),
                 "p_ri": np.concatenate([folds[S][f"{a}_p_ri"] for S in SEASONS])}] for a in ARMS}
    y, storms = A["dI"][ho], A["storm"][ho]
    first = pd.read_csv(CONFIGS / "analog_storms.csv").set_index("atcf_id")["first_fix"]
    age = ((pd.to_datetime(pd.Series(A["time"][ho]), utc=True)
            - pd.to_datetime(first.reindex(storms).to_numpy(), utc=True)).dt.total_seconds() / 3600).to_numpy()
    groups = EF.groups(y, age)
    c = compare(arms, ("env", "shipsir"), storms, y, groups, own_ci=tuple(arms))
    res = {"n_eval": int(len(ho)), "n_storms": int(len(np.unique(storms))),
           "groups_n": {g: int(m.sum()) for g, m in groups.items()}, "point": c["point"], "ci": c["ci"]}
    keep = ["shipsir+analogs-shipsir", "env+analogs-env", "analogs-shipsir", "analogs-env"]
    res["diff"] = {k: c["diff"][k] for k in keep}
    pc = res["diff"]["shipsir+analogs-shipsir"]["mae_all"]
    res["primary"] = {"point": c["point"]["shipsir+analogs"]["mae_all"] - c["point"]["shipsir"]["mae_all"],
                      "ci": pc, "pass": bool(pc[1] < 0)}
    sc = res["diff"]["env+analogs-env"]["mae_all"]
    res["secondary"] = {"point": c["point"]["env+analogs"]["mae_all"] - c["point"]["env"]["mae_all"],
                        "ci": sc, "pass": bool(sc[1] < 0)}
    n_ci = len(arms) * (len(groups) + 2) + len(keep) * (len(groups) + 2)
    per, won = {}, 0
    yr = A["season"][ho]
    for S in SEASONS:
        m = yr == S
        ae = {a: np.abs(arms[a][0]["dI24"][m] - y[m]) for a in ARMS}
        d = ae["shipsir+analogs"] - ae["shipsir"]
        boots = M.storm_bootstrap(storms[m], n=1000, seed=0)
        n_ci += 1
        per[S] = {"n": int(m.sum()), "n_storms": int(len(np.unique(storms[m]))),
                  "mae": {a: float(v.mean()) for a, v in ae.items()},
                  "diff_primary": float(d.mean()), "ci_primary": M.ci([d[b].mean() for b in boots])[:2]}
        won += per[S]["diff_primary"] < 0
    res["per_season"], res["seasons_won"] = per, int(won)
    res["n_ci_differences"], res["n_rule_comparisons"] = n_ci, 2
    res["storms"] = sorted(np.unique(storms).tolist())
    res["params"] = {S: json.loads(str(folds[S]["params"])) for S in SEASONS}
    enc = {}
    for S in SEASONS:
        z = np.load(enc_run(S) / "result.npz", allow_pickle=False)
        enc[S] = {"train_min": float(z["train_s"]) / 60, "epochs": int(z["epochs_run"]),
                  "peak_ram_pct": float(z["peak_ram_pct"]), "max_gpu_gb": float(z["max_gpu_gb"])}
    res["encoders"] = enc
    json.dump(res, open(OUT / "results.json", "w"), indent=1,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else (int(o) if isinstance(o, np.integer)
                                                                         else float(o)))
    md = tables_md(res)
    (OUT / "results_tables.md").write_text(md, encoding="utf-8")
    print(md)
    return res


NAMES = {"persistence": "Persistence", "env": "env GBT", "shipsir": "SHIPS-IR GBT",
         "env+analogs": "env + analogs (PDAL-rr)", "shipsir+analogs": "SHIPS-IR + analogs (PDAL-rr)",
         "analogs": "Env-re-ranked PDAL analogs alone"}


def _ci(c, d=2):
    s = f"[{c[0]:+.{d}f}, {c[1]:+.{d}f}]"
    return f"**{s}**" if c[1] < 0 or c[0] > 0 else s


def tables_md(res):
    md = [f"Pooled held-out eval windows: {res['n_eval']} ({res['n_storms']} storms, 2017–2023); subgroups "
          f"{res['groups_n']}. CI-bearing differences: {res['n_ci_differences']} (rule comparisons: 2).", "",
          "| Arm | ΔI24 MAE | Intensifying | < 48 h | RI cases | RI Brier | ROC-AUC |", "|---|---|---|---|---|---|---|"]
    for a in ARMS:
        p, c = res["point"][a], res["ci"][a]
        md.append(f"| {NAMES[a]} | {p['mae_all']:.2f} [{c['mae_all'][0]:.2f}, {c['mae_all'][1]:.2f}] | "
                  f"{p['mae_intensifying']:.2f} | {p['mae_young']:.2f} | {p['mae_ri']:.1f} | {p['brier']:.4f} | "
                  f"{p['auc']:.3f} [{c['auc'][0]:.3f}, {c['auc'][1]:.3f}] |")
    md += ["", "Paired differences (95% storm-bootstrap CI; bold = excludes zero):", "",
           "| Comparison | ΔI24 MAE | Intensifying | < 48 h | RI cases | RI Brier | ROC-AUC |",
           "|---|---|---|---|---|---|---|"]
    for k, d in res["diff"].items():
        a, b = k.split("-")
        pt = res["point"][a]["mae_all"] - res["point"][b]["mae_all"]
        md.append(f"| {NAMES[a]} − {NAMES[b]} | {pt:+.2f} {_ci(d['mae_all'])} | {_ci(d['mae_intensifying'])} | "
                  f"{_ci(d['mae_young'])} | {_ci(d['mae_ri'], 1)} | {_ci(d['brier'], 4)} | {_ci(d['auc'], 3)} |")
    md += ["", f"Per season (held out). Seasons where SHIPS-IR + analogs has the lower point MAE: "
           f"{res['seasons_won']} of 7.", "",
           "| Season | n (storms) | Persistence | env | SHIPS-IR | env + analogs | SHIPS-IR + analogs | Analogs alone | "
           "SHIPS-IR + analogs − SHIPS-IR |", "|---|---|---|---|---|---|---|---|---|"]
    for S, p in res["per_season"].items():
        m = p["mae"]
        md.append(f"| {S} | {p['n']} ({p['n_storms']}) | {m['persistence']:.2f} | {m['env']:.2f} | {m['shipsir']:.2f} | "
                  f"{m['env+analogs']:.2f} | {m['shipsir+analogs']:.2f} | {m['analogs']:.2f} | "
                  f"{p['diff_primary']:+.2f} {_ci(p['ci_primary'])} |")
    md += ["", "Encoders (fixed 12 epochs): " + ", ".join(
        f"{S}: {e['train_min']:.1f} min, peak RAM {e['peak_ram_pct']:.1f}%, GPU {e['max_gpu_gb']:.2f} GB"
        for S, e in res["encoders"].items())]
    return "\n".join(md) + "\n"
