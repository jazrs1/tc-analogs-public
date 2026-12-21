"""The paper's final evaluation, with the frozen configuration (configs/final_config.yaml). One command:

    set TC_ANALOGS_WORKERS=0
    .venv\\Scripts\\python.exe -m tc_analogs.final_run                                 # rehearsal on validation
    .venv\\Scripts\\python.exe -m tc_analogs.final_run --split test --final-test-run   # THE test run (once)

Rehearsal (default, --split val): runs every step below on the 2023 validation storms and checks that it reproduces
the validation numbers already reported (docs/paper/val_numbers.json, <exports>/pdal_v3/status_check.json,
<exports>/pdal_v3/mse_knn/results.json, the stored arm E predictions, <exports>/env_v1/results.json); the
operational row is skipped (the validation windows cannot be both database and query).

Test (--split test --final-test-run): refused unless both flags are given. Preflight, before any test window is
built: the 9 pinned checkpoints (PDAL, MSE, arm E) match their SHA-256 in final_config.yaml; the output directory
has no results yet; the SHIPS files are present; every test storm's OFCL a-deck is in the cache, downloading any
that are missing (the only download; it stops before any evaluation if one cannot be fetched). Nothing is trained
or tuned here, except the two SHIPS GBT baselines, refitted deterministically on the train split with pinned
hyperparameters (final_config.yaml ships_baselines).

Steps (both modes):
  1. Database: the train windows (<exports>/pdal_v2/tables.npz) and the train embeddings stored with each pinned
     PDAL checkpoint (the ones every validation number used); frozen features from <exports>/pdal_v2b/frozen.
  2. Queries: the split's windows (StormWindowDataset, filters as built: land at t and t+24 h, TS/HU at the start
     frame t), embedded with each pinned checkpoint (bf16, as in training).
  3. Arms: PDAL + kNN (k = 50, IDW, one neighbour per storm), 3 seeds; MSE features + kNN (the MSE network's
     hidden features, same retrieval; train features from <exports>/pdal_v3/mse_knn); MSE regression + RI head; frozen
     ImageNet + kNN (IDW, the k stored with it); persistence; 12 h trend; NHC OFCL (upper reference, matched
     windows); sensitivity row "t+24 h tropical filter (evaluation and retrieval database)"; test only: the
     operational row (train + 2023 database, tc_analogs.final_db). Test plan (tc_analogs.final_extras): arm E
     (pinned intensity-estimation recipe, nowcast only); SHIPS-IR GBT and SHIPS-IR + PDAL-rr analogs GBT (env v1,
     reported on the eval windows with complete SHIPS predictors).
  4. Metrics on the eval-eligible windows, storm-bootstrap CIs (1,000, seed 0), paired PDAL - arm differences; RI
     contingency at the frozen threshold 0.115 (never re-tuned).
  5. Decisions (docs/results/test_plan.md): the two rule comparisons, MSE features + kNN - MSE head (dI24 MAE) and
     PDAL + kNN - arm E (nowcast MAE), paired storm-bootstrap CIs, verdict = whole CI below zero.
Writes <exports>/final_<split>/{results.json, tables.md}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from tc_analogs import calibration as C
from tc_analogs import environment as E
from tc_analogs import final_db, final_extras, ofcl, v1, v2, v2b, v3
from tc_analogs import v2b_metrics as M
from tc_analogs.analog import EmbeddingNet, FrozenFeatures
from tc_analogs.paths import CONFIGS, PATHS, REPO_ROOT
from tc_analogs.v2_metrics import RI_KT, Standardizer, knn_neighbors, trend_12h
from tc_analogs.v2b_report import arm_table, load
from tc_analogs.v3_mse_knn import Penultimate
from tc_analogs.v3_status_check import TROPICAL, status_t24

CONFIG = CONFIGS / "final_config.yaml"
CKPT_ROOT = PATHS.exports / "pdal_v2b"
MSEKNN_DIR = PATHS.exports / "pdal_v3" / "mse_knn"  # train features of the pinned MSE checkpoints (v3_mse_knn)
TOL_KT, TOL_PROB = 0.05, 0.002  # rehearsal acceptance: |reproduced - reported|
# The committed record of the one test run. <exports> is gitignored, so on its own its results.json would let a fresh
# clone, or a different TC_ANALOGS_PATHS, open the test split a second time.
TEST_RECORD = REPO_ROOT / "docs" / "results" / "test_results.md"
METRICS = ("dI_mae", "dI_skill", "dI_mae_ri", "now_mae", "brier", "bss", "auc")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_mode(split, final_test_run):
    """Refuse the test split unless explicitly confirmed (called before anything reads test IDs)."""
    if split not in ("val", "test"):
        raise SystemExit(f"--split must be val or test, not {split!r}")
    if split == "test" and not final_test_run:
        raise SystemExit("the test split needs --final-test-run (the single final run)")


def preflight(split, cfg, out):
    """Checkpoint hashes, the output directory and (test) the a-deck cache, before any metric is computed."""
    if split == "test" and TEST_RECORD is not None and TEST_RECORD.exists():
        raise SystemExit(f"the test split has been spent: its one run is recorded in {TEST_RECORD}")
    bad = []
    for kind in ("pdal", "mse_baseline", "arm_e"):
        for c in cfg["checkpoints"][kind]:
            p = CKPT_ROOT / c["path"]
            if not p.is_file() or sha256(p) != c["sha256"]:
                bad.append(str(p))
    if bad:
        raise SystemExit(f"checkpoint missing or SHA-256 mismatch: {bad}")
    feats = [MSEKNN_DIR / f"features_s{i}.npz" for i in range(len(cfg["checkpoints"]["mse_baseline"]))]
    if not all(f.is_file() for f in feats):
        raise SystemExit("MSE-feature train database missing: run python -m tc_analogs.v3_mse_knn (validation only)")
    if split == "test" and (out / "results.json").exists():
        raise SystemExit(f"{out / 'results.json'} exists: the {split} run has already been done")
    if not all(f.is_file() for f in E.FILES.values()):
        raise SystemExit(f"SHIPS developmental files missing: {list(E.FILES.values())}")
    if split == "test":
        storms = json.loads((CONFIGS / "analog_splits.json").read_text())["test"]
        cached = lambda s: (ofcl.CACHE / ofcl.adeck_url(s).rsplit("/", 1)[1]).is_file()  # noqa: E731
        for s in storms:  # download only (scripts/fetch_test_adecks.py does the same); nothing is evaluated here
            if not cached(s):
                try:
                    ofcl.fetch(s)
                except Exception as e:  # noqa: BLE001
                    print(f"a-deck fetch failed for {s}: {e}", flush=True)
        missing = [s for s in storms if not cached(s)]
        if missing:
            raise SystemExit(f"a-decks missing for {missing}: fetch them by hand from https://ftp.nhc.noaa.gov/atcf/ "
                             f"into {ofcl.CACHE}, then rerun (nothing was evaluated)")


def query_ids(split):
    s = json.loads((CONFIGS / "analog_splits.json").read_text())
    return s[split]


def embed(model, ds, device, log, channels_last=True):
    """Model outputs for ds, built the way the stored outputs were (trained nets channels-last, as in training;
    the frozen features without it, as in v2.frozen / v2b.frozen_embeddings)."""
    model = model.to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    out = v1.forward_all(model, v1.loader(ds), device, log)
    del model
    torch.cuda.empty_cache() if device.type == "cuda" else None
    return out


def knn_products(q, db_emb, db_storm, db_I, db_dI, k):
    idx, dist = knn_neighbors(torch.as_tensor(q).cuda() if torch.cuda.is_available() else q, db_emb, db_storm, k)
    return M.weighted_products(idx, dist, db_I, db_dI, k, "idw")


def table_md(t, arms, names, thr_rows):
    rows = ["| Method | n (storms, RI) | ΔI24 MAE (kt) | Skill vs persistence | MAE on RI cases (kt) | Nowcast MAE (kt) | "
            "Brier | BSS | ROC-AUC | Hit rate / FAR at 0.115 | PDAL − method, ΔI24 MAE |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        p, c = t["point"][a], t["ci"][a]

        def f(m, nd):
            v, lohi = p[m][0], c[m]
            if not np.isfinite(v):
                return "–"
            return f"{v:.{nd}f}" + (f" [{lohi[0]:.{nd}f}, {lohi[1]:.{nd}f}]" if np.isfinite(lohi[0]) else "")
        d = t["diff_ci"].get(f"pdal-{a}", {}).get("dI_mae")
        dtxt = ""
        if d is not None:
            dtxt = f"{t['point']['pdal']['dI_mae'][0] - p['dI_mae'][0]:+.2f} [{d[0]:+.2f}, {d[1]:+.2f}]"
        th = thr_rows.get(a)
        rows.append(f"| {names[a]} | {t['n']} ({t['n_storms']}, {t['n_ri']}) | {f('dI_mae', 2)} | {f('dI_skill', 2)} | "
                    f"{f('dI_mae_ri', 1)} | {f('now_mae', 2)} | {f('brier', 4)} | {f('bss', 2)} | {f('auc', 3)} | "
                    f"{'–' if th is None else f'{th[0]:.2f} / {th[1]:.2f}'} | {dtxt or '–'} |")
    return rows


def contingency(runs, y, thr):
    """Hit rate and false-alarm ratio at thr, seeds pooled (as the threshold was fixed)."""
    c = M.contingency_at(np.concatenate([r["p_ri"] for r in runs]), np.tile(y, len(runs)), thr)
    return (float(c["hit_rate"]), float(c["false_alarm_ratio"]))


def strip(t):
    """arm_table output without its per-window-set F1 thresholds (the frozen 0.115 is used instead)."""
    return {k: v for k, v in t.items() if k != "threshold"}


def main(argv=None):
    ap = argparse.ArgumentParser(description="final evaluation with the frozen configuration")
    ap.add_argument("--split", default="val")
    ap.add_argument("--final-test-run", action="store_true")
    ap.add_argument("--preflight", action="store_true",
                    help="label-free check of the test inputs (frames, lead-0 SHIPS without VMAX, a-decks); no metric")
    a = ap.parse_args(argv)
    if a.preflight:
        if a.final_test_run:
            raise SystemExit("--preflight and --final-test-run are exclusive")
        from tc_analogs import final_preflight

        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        res = final_preflight.run()
        print(json.dumps(res["totals"]), flush=True)
        print(f"wrote {final_preflight.OUT}", flush=True)
        return res
    check_mode(a.split, a.final_test_run)
    v1.WORKERS = 0  # data loading in the main process (RAM); same results as with workers
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = yaml.safe_load(CONFIG.read_text())
    k, thr = cfg["retrieval"]["k"], float(cfg["retrieval"]["ri_alert_threshold"])
    out = PATHS.exports / f"final_{a.split}"
    preflight(a.split, cfg, out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "events.log"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    T = np.load(v2.OUT / "tables.npz", allow_pickle=False)
    TR = {kk[3:]: T[kk] for kk in T.files if kk.startswith("tr_")}
    VA = {kk[3:]: T[kk] for kk in T.files if kk.startswith("va_")}
    base_rate = float((TR["dI"] >= RI_KT).mean())
    ds = v1.dataset(query_ids(a.split))
    Q = v2.table(ds)
    if a.split == "val" and not (np.array_equal(Q["storm"], VA["storm"]) and np.array_equal(Q["time"], VA["time"])):
        raise SystemExit("validation windows differ from tables.npz")
    ev = Q["eval"]
    print(f"{a.split}: {len(Q['storm'])} windows, {int(ev.sum())} eval-eligible", flush=True)

    pdal, oper, pdal_f, mse, check, pdal_q = [], [], [], [], {}, []
    tr_ok = np.isin(status_t24(TR["storm"], TR["time"]), TROPICAL)
    q_ok = np.isin(status_t24(Q["storm"], Q["time"]), TROPICAL)
    for c in cfg["checkpoints"]["pdal"]:
        ck = CKPT_ROOT / c["path"]
        stored = load(ck.parent / "result.npz")
        net = EmbeddingNet(pretrained=False)
        net.load_state_dict(torch.load(ck, map_location="cpu"))
        q = embed(net, ds, device, log)
        pdal_q.append(q)
        if a.split == "val":
            check[f"emb_maxdiff_{ck.parent.name}"] = float(np.abs(q - stored["val_emb"]).max())
        pdal.append(knn_products(q, stored["tr_emb"], TR["storm"], TR["I"], TR["dI"], k))
        pdal_f.append(knn_products(q, stored["tr_emb"][tr_ok], TR["storm"][tr_ok], TR["I"][tr_ok], TR["dI"][tr_ok], k))
        if a.split == "test":
            db = final_db.database(stored, TR, VA, "train+val")
            oper.append(final_db.forecast(q, db, k))
    sI, sD = Standardizer(TR["I"]), Standardizer(TR["dI"])
    mse_knn = []
    for i, c in enumerate(cfg["checkpoints"]["mse_baseline"]):
        net = v2.RegressionRI()
        net.load_state_dict(torch.load(CKPT_ROOT / c["path"], map_location="cpu"))
        o = embed(net, ds, device, log)
        mse.append({"dI24": sD.inverse(o[:, 1]), "I_t": sI.inverse(o[:, 0]), "p_ri": 1.0 / (1.0 + np.exp(-o[:, 2]))})
        stored = load(MSEKNN_DIR / f"features_s{i}.npz")  # MSE features + kNN: same network, same retrieval
        qm = embed(Penultimate(net), ds, device, log)
        if a.split == "val":
            check[f"emb_maxdiff_mse_features_s{i}"] = float(np.abs(qm - stored["va"]).max())
        mse_knn.append(knn_products(qm, stored["tr"], TR["storm"], TR["I"], TR["dI"], k))
    fz = load(v2b.OUT / "frozen" / "result.npz")
    k_frozen = int(load(v2.OUT / "frozen" / "result.npz")["k"])
    qf = embed(FrozenFeatures(), ds, device, log, channels_last=False)
    if a.split == "val":
        check["emb_maxdiff_frozen"] = float(np.abs(qf - fz["val_emb"]).max())
    frozen = knn_products(qf, fz["tr_emb"], TR["storm"], TR["I"], TR["dI"], k_frozen)
    frozen_f = knn_products(qf, fz["tr_emb"][tr_ok], TR["storm"][tr_ok], TR["I"][tr_ok], TR["dI"][tr_ok], k_frozen)
    I12 = np.full(len(Q["storm"]), np.nan)
    import pandas as pd
    for s in np.unique(Q["storm"]):
        m = Q["storm"] == s
        I12[m] = v2.best_track_intensity(s, pd.to_datetime(Q["time"][m], utc=True) - pd.Timedelta(hours=12))
    trend = trend_12h(Q["I"], I12)
    trend[np.isnan(trend)] = 0.0

    # test plan: arm E (nowcast) and the SHIPS-IR baselines (tc_analogs.final_extras)
    e_ckpts = [CKPT_ROOT / c["path"] for c in cfg["checkpoints"]["arm_e"]]
    e_pred = final_extras.arm_e_predict(query_ids(a.split), e_ckpts, Q, device, log)
    arm_e = [{"dI24": None, "p_ri": None, "I_t": p} for p in e_pred]
    H = load(PATHS.exports / "env_v0" / "hist12.npz")
    if a.split == "val":
        check["hist12_equal_env_v0"] = float(np.array_equal(I12, H["va"], equal_nan=True))
        for s, (c, p) in enumerate(zip(e_ckpts, e_pred)):
            check[f"arm_e_maxdiff_s{s}"] = float(np.abs(p - load(c.parent / "result.npz")["val_pred"]).max())
    cases_tr = E.load(range(2017, 2024))  # env v1's cases; only train-split rows are fitted on
    cases_q = cases_tr if a.split == "val" else E.load_test(final_test_run=a.final_test_run)
    pd_tr = [load((CKPT_ROOT / c["path"]).parent / "result.npz")["tr_emb"] for c in cfg["checkpoints"]["pdal"]]
    ships_rows, ships, ships_n = final_extras.ships_arms(TR, H["tr"], Q, I12, ev, cases_tr, cases_q, pd_tr, pdal_q,
                                                         cfg)

    def sub(r, sel):
        return {kk: (None if r.get(kk) is None else np.asarray(r[kk])[sel]) for kk in ("dI24", "p_ri", "I_t")}

    names_extra = {"shipsir": "SHIPS-IR GBT (env v1, refitted)", "shipsir_pdalrr":
                   "SHIPS-IR + analogs GBT (PDAL-rr; env v1, refitted)"}

    def arms_for(sel, pd_runs, fz_run):
        return {"pdal": [sub(r, sel) for r in pd_runs], "mse_knn": [sub(r, sel) for r in mse_knn],
                "mse": [sub(r, sel) for r in mse],
                "frozen_raw": [sub(fz_run, sel)],
                "persistence": [{"dI24": np.zeros(sel.sum()), "p_ri": np.zeros(sel.sum()), "I_t": None}],
                "trend": [{"dI24": trend[sel], "p_ri": (trend[sel] >= RI_KT).astype(float), "I_t": None}]}

    names = {"pdal": "PDAL + kNN (train database)", "mse_knn": "MSE features + kNN",
             "mse": "MSE regression head (direct)",
             "frozen_raw": "Frozen ImageNet + kNN", "persistence": "Persistence", "trend": "12 h trend",
             "oper": "PDAL + kNN, operational (train + 2023 database)", "ofcl": "NHC OFCL (upper reference)"}
    res, md = {"split": a.split, "k": k, "threshold": thr, "checks": check}, []
    sets = {"main": (ev, pdal, frozen)}
    sets["t24_filter"] = (ev & q_ok, pdal_f, frozen_f)
    for name, (sel, pd_runs, fz_run) in sets.items():
        arms = arms_for(sel, pd_runs, fz_run)
        if name != "main":
            arms.pop("mse_knn")  # its database is not status-filtered; the sensitivity row is about PDAL
        if name == "main" and oper:
            arms["oper"] = [sub(r, sel) for r in oper]
        t = arm_table(arms, Q["storm"][sel], Q["dI"][sel], Q["I"][sel], base_rate,
                      diffs=tuple(x for x in arms if x != "pdal"))
        y = Q["dI"][sel] >= RI_KT
        thr_rows = {x: contingency(arms[x], y, thr) for x in arms if x not in ("persistence", "trend")}
        res[name] = dict(strip(t), contingency_at_threshold=thr_rows)
        if name == "main":  # H3: calibration of the RI probability (10 equal-width bins; seed mean)
            res["calibration"] = {}
            for x in ("pdal", "mse", "frozen_raw") + (("oper",) if "oper" in arms else ()):
                st = [dict(C.brier_decomposition(r["p_ri"], y), ece=C.ece(r["p_ri"], y)) for r in arms[x]]
                res["calibration"][x] = {m: float(np.mean([d[m] for d in st])) for m in st[0]}
            md += ["## H3 calibration (seed mean)", "", "| Method | Brier | Reliability | Resolution | ECE | Mean p |",
                   "|---|---|---|---|---|---|"] + [
                f"| {names[x]} | {c['brier']:.4f} | {c['reliability']:.4f} | {c['resolution']:.4f} | {c['ece']:.3f} | "
                f"{c['mean_p']:.3f} |" for x, c in res["calibration"].items()] + [""]
        title = ("Main table: eval-eligible windows" if name == "main" else
                 "Sensitivity: t+24 h tropical filter (evaluation and retrieval database)")
        md += [f"## {title}", ""] + table_md(t, arms, names, thr_rows) + [""]

    v0, v24 = ofcl.match(Q["storm"][ev], Q["time"][ev])
    ok = np.isfinite(v0) & np.isfinite(v24)
    o_dI = v24 - v0
    sel = np.flatnonzero(ev)[ok]
    oarms = {"pdal": [sub(r, sel) for r in pdal], "mse": [sub(r, sel) for r in mse],
             "ofcl": [{"dI24": o_dI[ok], "p_ri": (o_dI[ok] >= RI_KT).astype(float), "I_t": v0[ok]}],
             "persistence": [{"dI24": np.zeros(ok.sum()), "p_ri": np.zeros(ok.sum()), "I_t": None}]}
    t = arm_table(oarms, Q["storm"][sel], Q["dI"][sel], Q["I"][sel], base_rate, diffs=("mse", "ofcl", "persistence"))
    y = Q["dI"][sel] >= RI_KT
    thr_rows = {"pdal": contingency(oarms["pdal"], y, thr), "mse": contingency(oarms["mse"], y, thr),
                "ofcl": contingency(oarms["ofcl"], y, 0.5)}
    res["ofcl"] = dict(strip(t), contingency_at_threshold=thr_rows, matched=int(ok.sum()), eval=int(ev.sum()))
    md += [f"## NHC OFCL (upper reference): {int(ok.sum())} of {int(ev.sum())} eval windows have a forecast", ""]
    md += table_md(t, oarms, names, thr_rows) + ["", "OFCL's hit rate / FAR is for its yes/no forecast (ΔI24 ≥ 30 kt)."]

    # decisions: the two pre-committed rule comparisons (docs/results/test_plan.md), on the eval-eligible windows
    darms = {"mse_knn": [sub(r, ev) for r in mse_knn], "mse": [sub(r, ev) for r in mse],
             "pdal": [sub(r, ev) for r in pdal], "arm_e": [sub(r, ev) for r in arm_e]}
    res["decisions"] = final_extras.decisions(darms, {"dI": Q["dI"][ev], "I": Q["I"][ev]}, Q["storm"][ev])
    e_mae = [float(np.abs(p[ev] - Q["I"][ev]).mean()) for p in e_pred]
    res["arm_e"] = {"now_mae_per_seed": e_mae, "now_mae": float(np.mean(e_mae))}
    md += ["", "## Decisions: the two pre-committed test comparisons (docs/results/test_plan.md)", "",
           f"Eval-eligible windows: {int(ev.sum())} ({len(set(Q['storm'][ev]))} storms). Paired storm bootstrap, "
           f"{final_extras.B} resamples, seed {final_extras.SEED}, 3-seed mean inside each resample. Pass = the whole "
           "95% CI below zero. Two rule comparisons; no other test claims.", "",
           "| Rule | Comparison (first − second) | First | Second | Difference | 95% CI | Verdict |",
           "|---|---|---|---|---|---|---|"]
    for kk, d in res["decisions"].items():
        md.append(f"| {kk} | {d['label']} | {d['first']:.2f} | {d['second']:.2f} | {d['point']:+.2f} | "
                  f"[{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] | **{'PASS' if d['passed'] else 'FAIL'}** |")
    md += ["", "Arm E nowcast MAE per seed (kt): " + " / ".join(f"{x:.2f}" for x in e_mae)
           + f"; seed mean {res['arm_e']['now_mae']:.2f}."]

    # SHIPS-IR baselines (reported, no pass rule) on the eval windows with complete SHIPS predictors
    md += ["", f"## SHIPS-IR baselines (reported, no pass rule): {ships_n['n_complete']} of {ships_n['n_eval']} eval "
           "windows have complete environment, SHIPS IR and 12 h history", "",
           f"Dropped: no environment {ships_n['dropped_no_env']}, missing IR only {ships_n['dropped_missing_ir_only']}, "
           f"no 12 h history {ships_n['dropped_no_12h_history']}. GBTs refitted on {ships_n['n_train_rows']} train "
           "rows (2017–2022) with the pinned env v1 hyperparameters.", ""]
    if ships is None:  # no complete window: the baselines are unavailable; nothing else depends on them
        res["ships"] = {"counts": ships_n, "unavailable": True}
        md += ["No window has complete SHIPS predictors: the SHIPS-IR baselines are unavailable for this split.", ""]
    else:
        sarms = {"pdal": [sub(r, ships_rows) for r in pdal], **ships,
                 "persistence": [{"dI24": np.zeros(len(ships_rows)), "p_ri": np.zeros(len(ships_rows)), "I_t": None}]}
        t = arm_table(sarms, Q["storm"][ships_rows], Q["dI"][ships_rows], Q["I"][ships_rows], base_rate, diffs=())
        res["ships"] = dict(strip(t), counts=ships_n)
        md += table_md(t, sarms, {**names, **names_extra}, {}) + [""]

    if a.split == "val":
        res["rehearsal"] = rehearsal_check(res)
        md += ["", "## Rehearsal check against the reported validation numbers", "",
               f"Overall: **{'PASS' if res['rehearsal']['pass'] else 'FAIL'}** (tolerance {TOL_KT} kt, {TOL_PROB} "
               "for probabilities and AUC).", ""] + [f"- {x}" for x in res["rehearsal"]["lines"]]
    json.dump(res, open(out / "results.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist")
              else float(o))
    (out / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def rehearsal_check(res):
    """Compare the reproduced validation numbers with those already reported."""
    vn = json.loads((REPO_ROOT / "docs" / "paper" / "val_numbers.json").read_text())
    sc = json.loads((v3.OUT / "status_check.json").read_text())
    lines, ok = [], True

    def cmp(label, new, old, tol):
        nonlocal ok
        good = bool(np.isfinite(new) and abs(new - old) <= tol)
        ok &= good
        lines.append(f"{'ok  ' if good else 'FAIL'} {label}: reproduced {new:.4f}, reported {old:.4f}")

    for arm in ("pdal", "mse", "frozen_raw", "persistence", "trend"):
        for m in METRICS:
            old = vn["table1"]["point"][arm][m][0]
            if old is None or not np.isfinite(old):
                continue
            kt = m in ("dI_mae", "dI_mae_ri", "now_mae")
            tol = TOL_KT if kt else TOL_PROB
            cmp(f"main {arm} {m}", res["main"]["point"][arm][m][0], old, tol)
    mk = json.loads((MSEKNN_DIR / "results.json").read_text())["point"]["mse_knn"]
    for m in ("dI_mae", "now_mae", "brier", "auc"):
        cmp(f"main mse_knn {m}", res["main"]["point"]["mse_knn"][m][0], mk[m][0],
            TOL_KT if m in ("dI_mae", "now_mae") else TOL_PROB)
    for arm in ("pdal", "ofcl"):
        cmp(f"ofcl-set {arm} dI_mae", res["ofcl"]["point"][arm]["dI_mae"][0],
            vn["ofcl"]["point"][arm]["dI_mae"][0], TOL_KT)
    for arm in ("pdal", "mse", "frozen_raw"):
        cmp(f"t24-filter {arm} dI_mae", res["t24_filter"]["point"][arm]["dI_mae"][0],
            sc["cases"]["db_filter"]["point"][arm]["dI_mae"], TOL_KT)
    h3 = json.loads((v3.OUT / "calibration" / "results.json").read_text())["arms"]
    for arm in ("pdal", "mse"):
        for m in ("ece", "reliability", "resolution"):
            cmp(f"h3 {arm} {m}", res["calibration"][arm][m], h3[arm]["mean"][m], TOL_PROB)
    # test plan additions
    # primary rule comparison: equals v3_mse_knn's reported mse_knn - mse dI24 point and CI
    pr, mkd = res["decisions"]["primary"], json.loads((MSEKNN_DIR / "results.json").read_text())
    cmp("primary mse_knn-mse dI_mae point", pr["point"],
        mkd["point"]["mse_knn"]["dI_mae"][0] - mkd["point"]["mse"]["dI_mae"][0], TOL_KT)
    cmp("primary mse_knn-mse dI_mae CI low", pr["ci"][0], mkd["mse_knn-mse"]["dI_mae"][0], TOL_KT)
    cmp("primary mse_knn-mse dI_mae CI high", pr["ci"][1], mkd["mse_knn-mse"]["dI_mae"][1], TOL_KT)
    # arm E: reproduced predictions against each pinned checkpoint's stored val_pred, and the reported MAEs
    T = np.load(v2.OUT / "tables.npz", allow_pickle=False)
    ev, I = T["va_eval"].astype(bool), T["va_I"]
    for s in range(3):
        st = np.load(CKPT_ROOT / f"E_s{s}" / "result.npz")["val_pred"]
        cmp(f"arm E s{s} nowcast MAE vs stored val_pred", res["arm_e"]["now_mae_per_seed"][s],
            float(np.abs(st[ev] - I[ev]).mean()), TOL_KT)
        cmp(f"arm E s{s} max |pred - stored val_pred|", res["checks"][f"arm_e_maxdiff_s{s}"], 0.0, TOL_KT)
    cmp("arm E s0 nowcast MAE, 2 dp (verify_v1.md: 6.99)", round(res["arm_e"]["now_mae_per_seed"][0], 2), 6.99, 1e-9)
    cmp("arm E 3-seed nowcast MAE, 1 dp (pdal_v1.md: 6.9)", round(res["arm_e"]["now_mae"], 1), 6.9, 1e-9)
    sec = res["decisions"]["secondary"]
    cmp("secondary first = main pdal now_mae", sec["first"], res["main"]["point"]["pdal"]["now_mae"][0], 1e-9)
    lines.append(f"info secondary pdal-arm_e now_mae on validation: {sec['point']:+.4f} "
                 f"[{sec['ci'][0]:+.4f}, {sec['ci'][1]:+.4f}] (new: no earlier report used the pinned k = 50 PDAL arm)")
    # SHIPS-IR baselines: env v1's validation numbers (env_analogs_v1.md)
    ev1 = json.loads((PATHS.exports / "env_v1" / "results.json").read_text())
    good = res["ships"]["counts"]["n_complete"] == ev1["n_eval"] == 546
    ok &= good
    lines.append(f"{'ok  ' if good else 'FAIL'} SHIPS eval windows: reproduced {res['ships']['counts']['n_complete']}, "
                 f"reported {ev1['n_eval']}")
    cmp("hist12 equals env_v0/hist12.npz", res["checks"]["hist12_equal_env_v0"], 1.0, 1e-9)
    for arm, old in (("persistence", "persistence"), ("shipsir", "shipsir"), ("shipsir_pdalrr", "shipsir+pdalrr")):
        for m, mo, tol in (("dI_mae", "mae_all", TOL_KT), ("brier", "brier", TOL_PROB), ("auc", "auc", TOL_PROB)):
            if arm == "persistence" and m != "dI_mae":
                continue
            cmp(f"ships-set {arm} {m}", res["ships"]["point"][arm][m][0], ev1["point"][old][mo], tol)
    for kk, v in res["checks"].items():
        lines.append(f"info {kk}: {v:.2e}")
    return {"pass": bool(ok), "lines": lines}


if __name__ == "__main__":
    main()
