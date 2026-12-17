"""Test-plan additions to tc_analogs.final_run (docs/results/test_plan.md): arm E, the SHIPS-IR baselines and the
two pre-committed rule comparisons. Called only from final_run.main, so the test split stays behind its
--split test --final-test-run gate, preflight and refusal to run twice.

  arm_e_predict      the pinned arm E checkpoints (intensity-estimation recipe, v2b.train_e) on the split's windows:
                     single frame t, fp32, v2b.predict_kt with v1.loader, exactly as the stored val_pred were made.
  ships_arms         env v1's SHIPS-IR GBT and SHIPS-IR + PDAL-rr analogs GBT, refitted on env v1's training rows
                     (train split 2017-2022) with the hyperparameters pinned in final_config.yaml (env v1's
                     grouped-CV choices); queries get environment + SHIPS IR at t (exact synoptic match, no
                     imputation) and PDAL-rr analog products retrieved from the train database.
  paired_diff        storm-bootstrap CI of (arm a - arm b) for one metric, the seed mean inside every resample, the
                     same resamples as v2b_report.arm_table (1,000 storms, seed 0), so the CI equals arm_table's.
  decisions          the two rule comparisons and their verdicts (pass = the whole 95% CI below zero).
"""
from __future__ import annotations

import numpy as np
import torch

from tc_analogs import environment as E
from tc_analogs import v1, v2b
from tc_analogs import v2b_metrics as M
from tc_analogs.env_v0 import image_distances
from tc_analogs.env_v1 import W, analog_products
from tc_analogs.v2_metrics import RI_KT

B, SEED = 1000, 0
RULES = {  # the only two test claims (test_plan.md); first - second, pass if the whole 95% CI is below zero
    "primary": {"first": "mse_knn", "second": "mse", "metric": "dI_mae", "label":
                "MSE features + kNN - the same pinned MSE network's regression head, dI24 MAE (kt)"},
    "secondary": {"first": "pdal", "second": "arm_e", "metric": "now_mae", "label":
                  "PDAL + kNN - arm E, nowcast I_t MAE (kt)"},
}
FIELD = {"dI_mae": ("dI24", "dI"), "now_mae": ("I_t", "I")}


# ---- arm E ---------------------------------------------------------------------------------------------------------

def arm_e_predict(ids, ckpts, Q, device, log):
    """[n_seeds] arrays of nowcast I_t (kt) for the windows of Q (same order, asserted)."""
    ds = v2b.single_frame_dataset(ids)
    storms, t, _, _ = v1.window_table(ds)
    if not (np.array_equal(storms, Q["storm"]) and np.array_equal(t, Q["time"])):
        raise SystemExit("arm E windows differ from the query windows")
    out = []
    for p in ckpts:
        m = v2b.RecipeNet(pretrained=False)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        m = m.to(device)
        out.append(v2b.predict_kt(m, v1.loader(ds), device, log))
        del m
        torch.cuda.empty_cache() if device.type == "cuda" else None
    del ds
    return out


# ---- SHIPS-IR baselines -------------------------------------------------------------------------------------------

def features(storms, times, I, I12, cases):
    """Environment X [n, 6] and the SHIPS-IR GBT inputs [n, 24] (X, I_t, I_t - I_{t-12 h}, 16 IR00 items)."""
    X = E.match(storms, times, E.predictors(cases, "COHC"))
    IR = E.match(storms, times, E.ir_predictors(cases), columns=E.IR_PREDICTORS)
    return X, np.column_stack([X, I, I - I12, IR])


def fit_gbt(kind, X, y, seed, params):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    est = HistGradientBoostingRegressor if kind == "reg" else HistGradientBoostingClassifier
    return est(random_state=seed, **params).fit(X, y)


def ships_arms(TR, H_tr, Q, I12_q, q_eval, cases_tr, cases_q, tr_embs, q_embs, cfg):
    """SHIPS-IR GBT and SHIPS-IR + PDAL-rr analogs (one fit per PDAL seed) on the query rows with complete
    predictors among q_eval. tr_embs / q_embs: per PDAL seed, train-database and query embeddings."""
    X_tr, F_tr = features(TR["storm"], TR["time"], TR["I"], H_tr, cases_tr)
    X_q, F_q = features(Q["storm"], Q["time"], Q["I"], I12_q, cases_q)
    tr_rows = np.flatnonzero(np.isfinite(F_tr).all(1))
    q_rows = np.flatnonzero(q_eval & np.isfinite(F_q).all(1))
    env_ok = np.isfinite(X_tr).all(1)
    mu, sd = X_tr[env_ok].mean(0), X_tr[env_ok].std(0)
    Z_tr, Z_q = (X_tr - mu) / sd, (X_q - mu) / sd
    y_tr = TR["dI"][tr_rows]
    sc = cfg["ships_baselines"]
    counts = {"n_train_rows": int(len(tr_rows)), "n_eval": int(q_eval.sum()), "n_complete": int(len(q_rows)),
              "dropped_no_env": int((q_eval & ~np.isfinite(X_q).all(1)).sum()),
              "dropped_missing_ir_only": int((q_eval & np.isfinite(F_q[:, :8]).all(1)
                                              & ~np.isfinite(F_q[:, 8:]).all(1)).sum()),
              "dropped_no_12h_history": int((q_eval & np.isfinite(X_q).all(1) & ~np.isfinite(I12_q)).sum())}
    if len(q_rows) == 0:  # e.g. no IR00 in the test-year SHIPS file: reported as unavailable, the run continues
        return q_rows, None, counts

    def fit_predict(p, Xtr, Xq):
        reg = fit_gbt("reg", Xtr, y_tr, p["seed"], p["reg"])
        clf = fit_gbt("clf", Xtr, y_tr >= RI_KT, p["seed"], p["clf"])
        return {"dI24": reg.predict(Xq), "p_ri": clf.predict_proba(Xq)[:, 1], "I_t": None}

    arms = {"shipsir": [fit_predict(sc["shipsir"], F_tr[tr_rows], F_q[q_rows])], "shipsir_pdalrr": []}
    if len(sc["shipsir_pdalrr"]) != len(tr_embs):
        raise SystemExit("one SHIPS-IR + analogs fit per pinned PDAL seed")
    for p, tr_e, q_e in zip(sc["shipsir_pdalrr"], tr_embs, q_embs):
        d_tr = torch.cdist(torch.as_tensor(tr_e[tr_rows], dtype=torch.float32),
                           torch.as_tensor(tr_e, dtype=torch.float32)).numpy()
        a_tr, _ = analog_products(d_tr, TR["storm"][tr_rows], TR["storm"], Z_tr[tr_rows], Z_tr, TR["I"], TR["dI"], W,
                                  leave_storm_out=True)
        d_q = image_distances(q_e, tr_e, q_rows)
        a_q, _ = analog_products(d_q, Q["storm"][q_rows], TR["storm"], Z_q[q_rows], Z_tr, TR["I"], TR["dI"], W,
                                 leave_storm_out=False)
        arms["shipsir_pdalrr"].append(fit_predict(p, np.column_stack([F_tr[tr_rows], a_tr]),
                                                  np.column_stack([F_q[q_rows], a_q])))
    return q_rows, arms, counts


# ---- rule comparisons ---------------------------------------------------------------------------------------------

def _mae(runs, key, truth, ix):
    return float(np.mean([np.abs(np.asarray(r[key])[ix] - truth[ix]).mean() for r in runs]))


def paired_diff(runs_a, runs_b, key, truth, storms, n=B, seed=SEED):
    """Point and 95% storm-bootstrap CI of MAE(a) - MAE(b) (seed mean of per-run MAE, as arm_table)."""
    ix0 = np.arange(len(truth))
    boots = M.storm_bootstrap(storms, n=n, seed=seed)
    d = [_mae(runs_a, key, truth, b) - _mae(runs_b, key, truth, b) for b in boots]
    lo, hi, dropped = M.ci(d)
    return {"point": _mae(runs_a, key, truth, ix0) - _mae(runs_b, key, truth, ix0), "ci": [lo, hi],
            "first": _mae(runs_a, key, truth, ix0), "second": _mae(runs_b, key, truth, ix0),
            "n": int(len(truth)), "n_storms": int(len(set(storms))), "resamples": n, "seed": seed,
            "dropped": dropped}


def decisions(arms, truth, storms, rules=RULES):
    """{rule: point, CI, verdict} on the windows the arms are already restricted to. truth: {'dI', 'I'}."""
    out = {}
    for name, r in rules.items():
        key, tkey = FIELD[r["metric"]]
        d = paired_diff(arms[r["first"]], arms[r["second"]], key, np.asarray(truth[tkey], float), np.asarray(storms))
        out[name] = dict(r, **d, passed=bool(np.isfinite(d["ci"][1]) and d["ci"][1] < 0))
    return out
