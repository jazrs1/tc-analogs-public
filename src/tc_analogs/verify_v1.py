"""Verification v1: leave-one-season-out over 2017-2023 (rule: docs/results/verify_rule.md, committed before any
result). Three rule comparisons on held-out windows pooled over 7 folds:
  1. MSE features + kNN - the same MSE network's regression head (dI24 MAE, kt)
  2. PDAL + kNN nowcast (env v2 fold encoders) - the arm E recipe (I_t MAE, kt)
  3. |coverage - 0.80| of the analog 80% interval - the same for the quantile SHIPS-IR GBT (explore_v1 part a, LOSO)

Jobs (one at a time, scripts/run_verify_queue.py), outputs under <exports>/verify_v1/f<S>/:
    train_mse(S)   -> mse/result.npz   RegressionRI (pinned mse_baseline recipe), fixed 21 epochs, epoch-21 weights;
                                       head and penultimate-feature kNN products on the held-out windows
    train_e(S)     -> E/result.npz     arm E recipe (v2b.train_e), epochs_for(fold train windows), final weights
    pdal_job(S)    -> pdal.npz         kNN nowcast from env_v2/enc_<S> embeddings (nothing retrained)
    interval_job(S)-> intervals.npz    per-window 80% coverage indicators, analogs vs quantile SHIPS-IR
    gate_2023()                         the rule's implementation gates
    interval_check()                    pooled coverages reproduce explore_v1 (3,062 windows, 0.825 / 0.752)
Report: tc_analogs.verify_v1_report. Nothing from the held-out season is used for training, standardization or the
database. The 2024-2025 test years are never read (every storm list is asserted <= 2023).

Safety (as tc_analogs.v1): RAM checks in training and every evaluation pass (RamStop), per-epoch
last.pt with resume (kept until the run's result.npz exists), PAUSE file checked after every epoch (PauseStop,
raised after last.pt is written).
"""
from __future__ import annotations

import csv
import json
import random
import time

import numpy as np
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tc_analogs import encoder, env_v2, v1, v2, v2b
from tc_analogs import v2b_metrics as M
from tc_analogs.analog import StormCappedBatchSampler
from tc_analogs.paths import PATHS
from tc_analogs.v2_metrics import RI_KT, Standardizer, knn_neighbors

OUT = PATHS.exports / "verify_v1"
PAUSE_FILE = OUT / "PAUSE"
SEASONS = tuple(range(2017, 2024))
ORDER = (2023,) + tuple(S for S in SEASONS if S != 2023)
SEED = 0
K = 50  # the frozen retrieval (configs/final_config.yaml); the smoke test lowers it
MSE_LR, MSE_EPOCHS, HORIZON, WARMUP = 3e-4, 21, v2b.FU_EPOCHS, 1
E_EPOCHS = None  # None: epochs_for(fold training windows); the smoke test sets 2
SMOKE_LIMIT = None  # (train storms, held-out storms) in the smoke test only
RUN_ROOT = None  # the smoke test redirects every output here
PINNED = PATHS.exports / "pdal_v2b"
EXPLORE_COV = (0.825, 0.752)  # explore_v1 LOSO pooled 80% coverage (analogs, quantile SHIPS-IR), 3,062 windows
N_COMP3 = 3062


class PauseStop(RuntimeError):
    """The PAUSE file exists: the epoch finished and last.pt was written; the queue waits until it is deleted."""


def root():
    return RUN_ROOT or OUT


def fold_dir(S):
    return root() / f"f{S}"


def season(s):
    return int(str(s)[-4:])


def all_ids():
    tr, va = v1.splits()
    return encoder.assert_years(tr + va)


def fold_ids(S):
    """(train, held): split order (train list then val list), unsorted, as env_v2.encoder_job. Fold 2023's training
    storms are exactly the original train split, in its order."""
    ids = all_ids()
    train = [i for i in ids if season(i) != S]
    held = [i for i in ids if season(i) == S]
    if SMOKE_LIMIT:
        train, held = train[:SMOKE_LIMIT[0]], held[:SMOKE_LIMIT[1]]
    if set(train) & set(held):
        raise AssertionError("train and held-out storms overlap")
    return encoder.assert_years(train), encoder.assert_years(held)


def _save_log(run, state):
    if state["log"]:
        with open(run / "log.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(state["log"][0]))
            w.writeheader()
            w.writerows(state["log"])


def _pause_check(run, events, epoch, stopped):
    if PAUSE_FILE.exists() and not stopped:
        with open(events, "a") as f:
            f.write(f"PAUSE file after epoch {epoch}; last.pt written\n")
        raise PauseStop(f"PAUSE file found after epoch {epoch} of {run}")


def nbrs(q_emb, db_emb, db_storms, normalize=False):
    """v2b_report.neighbours with k = K (one window per storm, nearest first)."""
    q, d = torch.as_tensor(q_emb, dtype=torch.float32), torch.as_tensor(db_emb, dtype=torch.float32)
    if normalize:
        q, d = torch.nn.functional.normalize(q, dim=1), torch.nn.functional.normalize(d, dim=1)
    if torch.cuda.is_available():
        q = q.cuda()
    return knn_neighbors(q, d, db_storms, K)


def knn(q_emb, db_emb, DB):
    """The frozen retrieval: k = K, IDW 1/(d + 1e-6), one window per storm, database DB (storm, I, dI)."""
    idx, dist = nbrs(q_emb, db_emb, DB["storm"])
    return M.weighted_products(idx, dist, DB["I"], DB["dI"], K, "idw"), idx, dist


def _table_keys(T):
    return np.array([f"{s}|{t}" for s, t in zip(T["storm"], T["time"])])


# ---- comparison 1: MSE regression network, fixed 21 epochs ------------------------------------------------------

def train_mse(S, seed=SEED, max_seconds=None, monitor=None, out=None):
    """v2.train(kind 'mse', schedule 'cosine', lr 3e-4) on the fold's training storms: 1 warmup epoch, cosine to
    zero at epoch HORIZON (steps from the fold's own probe sampler), stopped after MSE_EPOCHS epochs; the final
    weights are kept (no selection). Label standardization from the fold's training windows. Then the head's and the
    penultimate-feature kNN's products on every held-out filtered window."""
    from tc_analogs.v3_mse_knn import Penultimate

    run = out or (fold_dir(S) / "mse")
    if (run / "result.npz").exists():
        print(f"{run} done; skipping", flush=True)
        return None
    run.mkdir(parents=True, exist_ok=True)
    events = run / "events.log"
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ids, held_ids = fold_ids(S)
    tr_aug, tr = encoder.dataset(train_ids, augment=True), encoder.dataset(train_ids)
    TR = v2.table(tr)
    if (TR["storm"].size and max(season(s) for s in TR["storm"]) > 2023) or S in {season(s) for s in TR["storm"]}:
        raise AssertionError(f"fold {S}: a held-out or 2024+ storm in the training windows")
    sI, sD = Standardizer(TR["I"]), Standardizer(TR["dI"])
    y = torch.tensor(np.stack([sI.z(TR["I"]), sD.z(TR["dI"]), (TR["dI"] >= RI_KT).astype(float)], 1),
                     dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    sampler = StormCappedBatchSampler(TR["storm"], v2.BATCH, v2.PER_STORM, generator=gen)
    train_dl = DataLoader(v1.Indexed(tr_aug), batch_sampler=sampler, num_workers=v1.WORKERS, pin_memory=True,
                          persistent_workers=v1.WORKERS > 0)
    model = v2.RegressionRI().to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=MSE_LR)
    probe = StormCappedBatchSampler(TR["storm"], v2.BATCH, v2.PER_STORM, generator=torch.Generator().manual_seed(10_000))
    spe = len(list(probe))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, v2.warmup_cosine(HORIZON * spe, WARMUP * spe))
    bce = nn.BCEWithLogitsLoss()
    epochs = MSE_EPOCHS
    print(f"f{S} mse: {len(tr)} train windows ({len(set(TR['storm']))} storms), {epochs} epochs (cosine horizon "
          f"{HORIZON} x {spe} steps); I {sI.mean:.1f}+-{sI.std:.1f}, dI24 {sD.mean:.1f}+-{sD.std:.1f}", flush=True)
    state = {"epoch": 0, "log": [], "train_s": 0.0}
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["numpy_rng"])
        gen.set_state(ck["sampler_rng"])
        if device.type == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        state = ck["state"]
        print(f"resumed from {run / 'last.pt'} after epoch {state['epoch']}", flush=True)
        with open(events, "a") as f:
            f.write(f"resumed after epoch {state['epoch']}\n")

    t_run, peak, stopped = time.time(), 0.0, False
    while state["epoch"] < epochs and not stopped:
        epoch = state["epoch"] + 1
        peak = max(peak, v1.ram_check(f"start of epoch {epoch}", events))
        model.train()
        t0, losses = time.time(), []
        for step, (x, idx) in enumerate(train_dl):
            if step % v1.RAM_CHECK_STEPS == 0:
                peak = max(peak, v1.ram_check(f"epoch {epoch} step {step}", events))
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            yb = y[idx].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                o = model(x)
            o = o.float()
            loss = ((o[:, 0] - yb[:, 0]) ** 2).mean() + ((o[:, 1] - yb[:, 1]) ** 2).mean() + bce(o[:, 2], yb[:, 2])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            if monitor:
                monitor()
            if max_seconds and time.time() - t_run > max_seconds:
                stopped = True
                break
        row = {"epoch": epoch, "steps": len(losses), "train_loss": float(np.mean(losses)), "dropped": sampler.dropped,
               "epoch_s": round(time.time() - t0, 1), "lr_end": opt.param_groups[0]["lr"],
               "max_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0,
               "ram_pct": round(psutil.virtual_memory().percent, 1), "partial": stopped}
        state["log"].append(row)
        print(row, flush=True)
        state["epoch"] = epoch
        state["train_s"] += time.time() - t0
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
                    "sampler_rng": gen.get_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None, "state": state},
                   run / "last.pt")
        _pause_check(run, events, epoch, stopped)
    _save_log(run, state)
    if max_seconds:
        return {"peak_ram_pct": peak, "epochs": state["epoch"], "train_s": state["train_s"]}
    torch.save(model.state_dict(), run / "final.pt")

    # evaluation with the epoch-21 weights: database = the fold's training windows, queries = held-out windows
    del tr_aug, train_dl
    ho = encoder.dataset(held_ids)
    HO = v2.table(ho)
    out_ho = v1.forward_all(model, v1.loader(ho), device, events)
    feat = Penultimate(model).to(device)
    f_db = v1.forward_all(feat, v1.loader(tr), device, events)
    f_ho = v1.forward_all(feat, v1.loader(ho), device, events)
    p, idx, dist = knn(f_ho, f_db, TR)
    log = state["log"]
    np.savez(run / "result.npz",
             **{f"ho_{k}": v for k, v in HO.items()}, ho_season=np.array([season(s) for s in HO["storm"]]),
             head_dI24=sD.inverse(out_ho[:, 1]), head_I_t=sI.inverse(out_ho[:, 0]),
             head_p_ri=1.0 / (1.0 + np.exp(-out_ho[:, 2])),
             knn_dI24=p["dI24"], knn_I_t=p["I_t"], knn_p_ri=p["p_ri"], nbr_idx=idx, nbr_dist=dist,
             db_storm=TR["storm"], db_time=TR["time"], f_db=f_db, f_ho=f_ho,
             label_I=np.array([sI.mean, sI.std]), label_dI=np.array([sD.mean, sD.std]), k=K,
             n_train=len(tr), n_train_storms=len(set(TR["storm"])), steps_per_epoch=spe,
             train_s=state["train_s"], epochs_run=state["epoch"], peak_ram_pct=peak,
             max_gpu_gb=max(r["max_gpu_gb"] for r in log) if log else 0.0)
    (run / "last.pt").unlink(missing_ok=True)
    ev = HO["eval"].astype(bool)
    print(f"f{S} mse: {state['epoch']} epochs, {state['train_s'] / 60:.1f} min; held-out eval windows {int(ev.sum())}: "
          f"head dI24 MAE {np.abs(sD.inverse(out_ho[:, 1]) - HO['dI'])[ev].mean():.2f}, "
          f"kNN {np.abs(p['dI24'] - HO['dI'])[ev].mean():.2f} kt", flush=True)
    return {"peak_ram_pct": peak, "epochs": state["epoch"], "train_s": state["train_s"]}


# ---- comparison 2: arm E ----------------------------------------------------------------------------------------

def train_e(S, seed=SEED, max_seconds=None, monitor=None, out=None):
    """v2b.train_e (L1 loss) on the fold's training storms: epochs_for(fold training windows) epochs, no
    per-epoch validation, the final-epoch weights kept. Then predictions on every held-out filtered window."""
    run = out or (fold_dir(S) / "E")
    if (run / "result.npz").exists():
        print(f"{run} done; skipping", flush=True)
        return None
    run.mkdir(parents=True, exist_ok=True)
    events = run / "events.log"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    shuffle_gen = torch.Generator().manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ids, held_ids = fold_ids(S)
    tr = v2b.single_frame_dataset(encoder.assert_years(train_ids))
    tr_storms, _, tr_kt, _ = v1.window_table(tr)
    if S in {season(s) for s in tr_storms}:
        raise AssertionError(f"fold {S}: a held-out storm in the training windows")
    epochs, batches = v2b.epochs_for(len(tr))
    if E_EPOCHS is not None:
        epochs = E_EPOCHS
    y = torch.tensor(tr_kt / v2b.LABEL_SCALE, dtype=torch.float32)
    print(f"f{S} E: {len(tr)} train windows ({len(set(tr_storms))} storms); {epochs} epochs x {batches} batches "
          f"(target {v2b.E_TARGET_STEPS} steps), L1", flush=True)
    train_dl = DataLoader(v1.Indexed(tr), batch_size=v2b.E_BATCH, shuffle=True, generator=shuffle_gen,
                          num_workers=v1.WORKERS, pin_memory=True, persistent_workers=v1.WORKERS > 0)
    model = v2b.RecipeNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=v2b.E_LR)
    crit = nn.L1Loss()
    state = {"epoch": 0, "log": [], "train_s": 0.0}
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["numpy_rng"])
        random.setstate(ck["py_rng"])
        shuffle_gen.set_state(ck["shuffle_rng"])
        if device.type == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        state = ck["state"]
        print(f"resumed from {run / 'last.pt'} after epoch {state['epoch']}", flush=True)
        with open(events, "a") as f:
            f.write(f"resumed after epoch {state['epoch']}\n")
    t_run, peak, stopped = time.time(), 0.0, False
    while state["epoch"] < epochs and not stopped:
        epoch = state["epoch"] + 1
        peak = max(peak, v1.ram_check(f"start of epoch {epoch}", events))
        model.train()
        t0, losses = time.time(), []
        for step, (x, idx) in enumerate(train_dl):
            if step % v1.RAM_CHECK_STEPS == 0:
                peak = max(peak, v1.ram_check(f"epoch {epoch} step {step}", events))
            l_ = crit(model(x.to(device, non_blocking=True)), y[idx].to(device))
            opt.zero_grad()
            l_.backward()
            opt.step()
            losses.append(l_.item())
            if monitor:
                monitor()
            if max_seconds and time.time() - t_run > max_seconds:
                stopped = True
                break
        row = {"epoch": epoch, "steps": len(losses), "train_loss": float(np.mean(losses)),
               "epoch_s": round(time.time() - t0, 1),
               "max_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0,
               "ram_pct": round(psutil.virtual_memory().percent, 1), "partial": stopped}
        state["log"].append(row)
        print(row, flush=True)
        state["epoch"] = epoch
        state["train_s"] += time.time() - t0
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "torch_rng": torch.get_rng_state(),
                    "numpy_rng": np.random.get_state(), "py_rng": random.getstate(),
                    "shuffle_rng": shuffle_gen.get_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None, "state": state},
                   run / "last.pt")
        _pause_check(run, events, epoch, stopped)
    _save_log(run, state)
    if max_seconds:
        return {"peak_ram_pct": peak, "epochs": state["epoch"], "train_s": state["train_s"]}
    torch.save(model.state_dict(), run / "final.pt")
    del train_dl
    ho = v2b.single_frame_dataset(encoder.assert_years(held_ids))
    ho_storms, ho_t, ho_kt, ho_fix = v1.window_table(ho)
    pred = v2b.predict_kt(model, v1.loader(ho), device, events)
    log = state["log"]
    np.savez(run / "result.npz", ho_storm=ho_storms, ho_time=ho_t, ho_kt=ho_kt, ho_fix=ho_fix,
             ho_eval=np.asarray(ho.eval_eligible, bool), ho_season=np.array([season(s) for s in ho_storms]),
             pred=pred, n_train=len(tr), n_train_storms=len(set(tr_storms)), epochs=epochs, batches=batches,
             train_s=state["train_s"], epochs_run=state["epoch"], peak_ram_pct=peak,
             max_gpu_gb=max(r["max_gpu_gb"] for r in log) if log else 0.0)
    (run / "last.pt").unlink(missing_ok=True)
    ev = np.asarray(ho.eval_eligible, bool)
    print(f"f{S} E: {state['epoch']} epochs, {state['train_s'] / 60:.1f} min; held-out eval windows {int(ev.sum())}: "
          f"nowcast MAE {np.abs(pred - ho_kt)[ev].mean():.2f} kt", flush=True)
    return {"peak_ram_pct": peak, "epochs": state["epoch"], "train_s": state["train_s"]}


# ---- comparison 2: PDAL kNN nowcast from the env v2 fold encoders -----------------------------------------------

def enc_windows(S):
    """env_v2/enc_<S> embeddings and window tables of every 2017-2023 filtered window (train table then val)."""
    z = np.load(env_v2.enc_run(S) / "result.npz", allow_pickle=False)
    A = {k: np.concatenate([z[f"tr_{k}"], z[f"va_{k}"]]) for k in ("storm", "time", "I", "dI", "eval")}
    A["eval"] = A["eval"].astype(bool)
    A["season"] = np.array([season(s) for s in A["storm"]])
    if A["season"].max() > 2023:
        raise ValueError("a 2024+ window in the env v2 embeddings")
    return np.concatenate([z["emb_tr"], z["emb_va"]]), A


def pdal_job(S, out=None):
    """PDAL + kNN on fold S: database = every filtered window of the training seasons, queries = the held-out
    storms' windows (all filtered, eval flag saved); the stored embeddings are used raw, as the frozen PDAL arm
    (v3_mse_knn.prods: neighbours(normalize=False), IDW, k = 50)."""
    path = out or (fold_dir(S) / "pdal.npz")
    if path.exists():
        print(f"{path} done; skipping", flush=True)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    v1.ram_check(f"pdal f{S}", path.parent / "events.log")
    emb, A = enc_windows(S)
    _, held_ids = fold_ids(S)
    db = np.flatnonzero(A["season"] != S)
    ho = np.flatnonzero(np.isin(A["storm"], held_ids))
    if (A["season"][ho] != S).any() or (A["season"][db] == S).any():
        raise AssertionError("fold rows mixed up")
    DB = {k: A[k][db] for k in ("storm", "I", "dI")}
    p, idx, dist = knn(emb[ho], emb[db], DB)
    if (A["season"][db[idx]] == S).any():
        raise AssertionError("a held-out window retrieved from its own season")
    np.savez(path, ho_storm=A["storm"][ho], ho_time=A["time"][ho], ho_I=A["I"][ho], ho_dI=A["dI"][ho],
             ho_eval=A["eval"][ho], ho_season=A["season"][ho], ho_rows=ho, db_rows=db, nbr_idx=idx, nbr_dist=dist,
             I_t=p["I_t"], dI24=p["dI24"], p_ri=p["p_ri"], k=K)
    ev = A["eval"][ho]
    print(f"f{S} pdal: {len(db)} database windows; {int(ev.sum())} held-out eval windows: nowcast MAE "
          f"{np.abs(p['I_t'] - A['I'][ho])[ev].mean():.2f} kt", flush=True)
    return {"n_ho_eval": int(ev.sum())}


# ---- comparison 3: interval calibration (explore_v1 part a, LOSO setting) ----------------------------------------

_A_CACHE = {}


def env_windows():
    if "A" not in _A_CACHE:
        _A_CACHE["A"] = env_v2.all_windows()
    return _A_CACHE["A"]


def analog_interval(A, z):
    """Per-window weighted empirical q0.10-q0.90 of the 50 re-ranked analogs' dI24 (explore_v1.part_a, LOSO)."""
    from tc_analogs import explore_v1 as X

    y = A["dI"][z["ho"]]
    q = X.weighted_quantiles(A["dI"][z["nbr_ho"]], X.idw(z["nbr_dist_ho"]))
    s = X.prob_scores(q, y)
    i10, i90 = list(X.TAUS).index(0.1), list(X.TAUS).index(0.9)
    return s["cov80"], q[:, i10], q[:, i90]


def interval_job(S, out=None):
    from tc_analogs import explore_v1 as X

    path = out or (fold_dir(S) / "intervals.npz")
    if path.exists():
        print(f"{path} done; skipping", flush=True)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    v1.ram_check(f"intervals f{S}", path.parent / "events.log")
    A = env_windows()
    z = dict(np.load(env_v2.OUT / f"fold_{S}.npz", allow_pickle=False))
    ho, trn = z["ho"], z["trn"]
    if (A["season"][ho] != S).any() or (A["season"][trn] == S).any():
        raise AssertionError("fold rows mixed up")
    y = A["dI"][ho]
    cov_an, lo_an, hi_an = analog_interval(A, z)
    pr = json.loads(str(z["params"]))["shipsir"]["reg"]
    q = X.quantile_gbt(X.hgb_params_reg(pr, wide=True), A["full"][trn], A["dI"][trn], A["full"][ho])
    s = X.prob_scores(q, y)
    i10, i90 = list(X.TAUS).index(0.1), list(X.TAUS).index(0.9)
    np.savez(path, ho_rows=ho, ho_storm=A["storm"][ho], ho_time=A["time"][ho], ho_season=A["season"][ho], y=y,
             cov_analog=cov_an, lo_analog=lo_an, hi_analog=hi_an, cov_quant=s["cov80"], lo_quant=q[:, i10],
             hi_quant=q[:, i90], params=json.dumps(pr))
    print(f"f{S} intervals: {len(ho)} windows; coverage analogs {cov_an.mean():.3f}, quantile {s['cov80'].mean():.3f}",
          flush=True)
    return {"n": int(len(ho))}


def interval_check(seasons=SEASONS):
    """The per-window coverage indicators reproduce explore_v1's LOSO pooled 80% coverages to 3 decimals on its
    3,062 windows. Returns (ok, details)."""
    Z = [dict(np.load(fold_dir(S) / "intervals.npz", allow_pickle=False)) for S in seasons]
    cov_a = np.concatenate([z["cov_analog"] for z in Z])
    cov_q = np.concatenate([z["cov_quant"] for z in Z])
    det = {"n": int(len(cov_a)), "cov_analog": float(cov_a.mean()), "cov_quant": float(cov_q.mean()),
           "expected": {"n": N_COMP3, "cov_analog": EXPLORE_COV[0], "cov_quant": EXPLORE_COV[1]}}
    ok = (det["n"] == N_COMP3 and round(det["cov_analog"], 3) == EXPLORE_COV[0]
          and round(det["cov_quant"], 3) == EXPLORE_COV[1])
    return ok, det


def analog_coverage_check():
    """CPU-only half of interval_check (no GBT fits): the analog coverage from env_v2's stored neighbours."""
    A = _tables_all()
    cov = []
    for S in SEASONS:
        z = dict(np.load(env_v2.OUT / f"fold_{S}.npz", allow_pickle=False))
        cov.append(analog_interval(A, z)[0])
    c = np.concatenate(cov)
    return {"n": int(len(c)), "cov_analog": float(c.mean())}


def _tables_all():
    """v2 tables.npz (train then val), the window order of env_v2.all_windows and the env v2 embeddings."""
    T = np.load(v2.OUT / "tables.npz", allow_pickle=False)
    A = {k: np.concatenate([T[f"tr_{k}"], T[f"va_{k}"]]) for k in ("storm", "time", "I", "dI", "eval")}
    A["eval"] = A["eval"].astype(bool)
    A["season"] = np.array([season(s) for s in A["storm"]])
    if A["season"].max() > 2023:
        raise ValueError("a 2024+ window in tables.npz")
    return A


# ---- implementation gates (fold 2023) ----------------------------------------------------------------------------

def _log_losses(path):
    return [float(r["train_loss"]) for r in csv.DictReader(open(path))]


LOSS_TOL = {"mse": 0.05, "E": 0.05}  # rule gate 2; amendment 1 step 2 may set the pinned seed spread
AMENDMENT_TOL = {"mse": 0.189, "E": 0.185}
BANDS = None  # amendment 2: {gate-3 name: (lo, hi)} replaces the +-1.0 kt band around the pinned value
AMEND2_SEEDS = (1, 2, 3)


def seeds_dir():
    return root() / "f2023_seeds"


def seed_bands(seeds=AMEND2_SEEDS):
    """Amendment 2: gate-3 bands [min - 1.0, max + 1.0] kt over the extra fold-2023 seeds of the MSE network and arm
    E, on the 568 eval-eligible 2023 windows (tables.npz order, checked). Returns (bands, per-seed values)."""
    T = np.load(v2.OUT / "tables.npz", allow_pickle=False)
    VA = {k[3:]: T[k] for k in T.files if k.startswith("va_")}
    encoder.assert_years(VA["storm"])
    ev, keys = VA["eval"].astype(bool), _table_keys(VA)
    vals = {"mse_head_dI24_mae": [], "E_nowcast_mae": []}
    for s in seeds:
        m = dict(np.load(seeds_dir() / f"mse_s{s}" / "result.npz", allow_pickle=False))
        e = dict(np.load(seeds_dir() / f"E_s{s}" / "result.npz", allow_pickle=False))
        for r in (m, e):
            if not (np.array_equal(_table_keys({"storm": r["ho_storm"], "time": r["ho_time"]}), keys)
                    and np.array_equal(r["ho_eval"].astype(bool), ev)):
                raise AssertionError(f"seed {s} windows differ from tables.npz")
        vals["mse_head_dI24_mae"].append(float(np.abs(m["head_dI24"][ev] - VA["dI"][ev]).mean()))
        vals["E_nowcast_mae"].append(float(np.abs(e["pred"][ev] - VA["I"][ev]).mean()))
    bands = {k: (min(v) - 1.0, max(v) + 1.0) for k, v in vals.items()}
    return bands, vals


def loss_check(got, ref, n=None, tol=0.05):
    """Max relative per-epoch train-loss difference over the first n epochs (all of ref when n is None); the
    epoch counts must match exactly (no silent truncation)."""
    ref = ref[:n] if n is not None else ref
    if len(got) != len(ref):
        return False, float("inf")
    d = max(abs(g - r) / abs(r) for g, r in zip(got, ref))
    return d <= tol, float(d)


def pinned_pdal_nowcast():
    """Pinned PDAL seed-0 kNN nowcast at k = 50 IDW (v3_mse_knn's pdal arm) on the 2023 validation windows,
    recomputed from pdal_v2b/pdal_lr1e-4_s0's stored embeddings (its stored I_t is at the tuned k)."""
    T = np.load(v2.OUT / "tables.npz", allow_pickle=False)
    TR = {k[3:]: T[k] for k in T.files if k.startswith("tr_")}
    VA = {k[3:]: T[k] for k in T.files if k.startswith("va_")}
    encoder.assert_years(TR["storm"])
    encoder.assert_years(VA["storm"])
    r = np.load(PINNED / v2b.job_name("pdal", 1e-4, 0) / "result.npz", allow_pickle=False)
    idx, dist = knn_neighbors(torch.as_tensor(r["val_emb"], dtype=torch.float32).to(
        "cuda" if torch.cuda.is_available() else "cpu"), r["tr_emb"], TR["storm"], 50)
    p = M.weighted_products(idx, dist, TR["I"], TR["dI"], 50, "idw")
    return p["I_t"], TR, VA


def gate_2023():
    """The rule's implementation gates on fold 2023 (trains on exactly the original train split). (ok, details)."""
    tr_ids, va_ids = v1.splits()
    train_ids, held_ids = fold_ids(2023)
    d = fold_dir(2023)
    mse = dict(np.load(d / "mse" / "result.npz", allow_pickle=False))
    E = dict(np.load(d / "E" / "result.npz", allow_pickle=False))
    pd_ = dict(np.load(d / "pdal.npz", allow_pickle=False))
    pin_now, TR, VA = pinned_pdal_nowcast()
    ev = VA["eval"].astype(bool)
    det = {"train_is_original_split": train_ids == list(tr_ids), "held_is_val_split": held_ids == list(va_ids)}
    # 1. hard gate: the 568 eval-eligible 2023 windows, same windows in every arm
    keys_va = _table_keys(VA)
    det["n_eval"] = {"mse": int(mse["ho_eval"].sum()), "E": int(E["ho_eval"].sum()), "pdal": int(pd_["ho_eval"].sum()),
                     "tables_va": int(ev.sum())}
    det["windows_match"] = {
        "mse": bool(np.array_equal(_table_keys({"storm": mse["ho_storm"], "time": mse["ho_time"]}), keys_va)
                    and np.array_equal(mse["ho_eval"].astype(bool), ev)),
        "E": bool(np.array_equal(_table_keys({"storm": E["ho_storm"], "time": E["ho_time"]}), keys_va)
                  and np.array_equal(E["ho_eval"].astype(bool), ev)),
        "pdal": bool(np.array_equal(_table_keys({"storm": pd_["ho_storm"], "time": pd_["ho_time"]}), keys_va)
                     and np.array_equal(pd_["ho_eval"].astype(bool), ev))}
    g1 = all(v == 568 for v in det["n_eval"].values()) and all(det["windows_match"].values())
    # 2. loop checks: per-epoch train loss within 5% of the pinned runs
    ok_m, dm = loss_check(_log_losses(d / "mse" / "log.csv"), _log_losses(PINNED / "mse_lr3e-4_s0" / "log.csv"),
                          MSE_EPOCHS, tol=LOSS_TOL["mse"])
    ok_e, de = loss_check(_log_losses(d / "E" / "log.csv"), _log_losses(PINNED / "E_s0" / "log.csv"),
                          tol=LOSS_TOL["E"])
    det["loss_tol"] = dict(LOSS_TOL)
    det["mse_loss_rel_diff_max"], det["E_loss_rel_diff_max"] = dm, de
    det["E_epochs"] = {"fold": int(E["epochs_run"]), "pinned": len(_log_losses(PINNED / "E_s0" / "log.csv"))}
    g2 = ok_m and ok_e
    # 3. sanity bands on the 568 windows
    y_dI, y_I = VA["dI"][ev], VA["I"][ev]
    pin_mse = np.load(PINNED / "mse_lr3e-4_s0" / "result.npz", allow_pickle=False)
    pin_e = np.load(PINNED / "E_s0" / "result.npz", allow_pickle=False)
    if not np.array_equal(_table_keys({"storm": pin_e["val_storms"], "time": pin_e["val_time"]}), keys_va):
        raise AssertionError("pinned E_s0 windows differ from tables.npz")
    mae = lambda f, y: float(np.abs(np.asarray(f)[ev] - y).mean())  # noqa: E731
    names = ("mse_head_dI24_mae", "E_nowcast_mae", "pdal_knn_nowcast_mae")
    pinned = (mae(pin_mse["dI24"], y_dI), mae(pin_e["val_pred"], y_I), mae(pin_now, y_I))
    if all(det["windows_match"].values()):  # the fold arrays are indexed by the tables.npz eval mask
        fold = (mae(mse["head_dI24"], y_dI), mae(E["pred"], y_I), mae(pd_["I_t"], y_I))
    else:
        fold = (None, None, None)
    for k, f, p in zip(names, fold, pinned):
        det[k] = {"fold": f, "pinned": p}
    lim = {k: (BANDS[k] if BANDS and k in BANDS else (det[k]["pinned"] - 1.0, det[k]["pinned"] + 1.0)) for k in names}
    band = {k: det[k]["fold"] is not None and lim[k][0] <= det[k]["fold"] <= lim[k][1] for k in names}
    det["bands"] = {k: list(v) for k, v in lim.items()}
    det["bands_ok"] = band
    g3 = all(band.values())
    det["gates"] = {"1_hard": bool(g1), "2_loop": bool(g2), "3_bands": bool(g3)}
    ok = bool(g1 and g2 and g3 and det["train_is_original_split"] and det["held_is_val_split"])
    det["pass"] = ok
    return ok, det
