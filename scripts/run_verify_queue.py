#!/usr/bin/env python
"""Verification v1 queue (tc_analogs.verify_v1; rule docs/results/verify_rule.md), daytime settings:

  * TC_ANALOGS_WORKERS=0 (forced here), BelowNormal priority, one job at a time behind a lock (refuses if any other
    tc-analogs queue lock is alive, in this checkout's exports or a sibling tc-analogs* checkout's);
  * RAM: training and evaluation stop cleanly above 80% system RAM (last.pt kept); the queue then waits until RAM
    has stayed below 70% for 2 minutes and resumes the job; no cap on pauses or waiting;
  * PAUSE: if data/exports/verify_v1/PAUSE exists, the current epoch finishes, last.pt is written and the queue
    waits until the file is deleted (also checked before every job);
  * a PROGRESS line in queue.log after each fold (fold, models done, minutes per run, estimated finish, Eastern).

    .venv/Scripts/python.exe scripts/run_verify_queue.py --smoke_then_full

Order: fold 2023 (MSE network, arm E, PDAL kNN products, interval products), then its implementation gates (stop
if any fails), then folds 2017-2022, then the comparison-3 reproduction check (stop if it fails), then the report.
The queue refuses to start unless env v2's fold encoders and fold files are present under PATHS.exports (a fresh
worktree has no data/exports: point TC_ANALOGS_PATHS at a paths YAML whose exports is the main checkout's).
"""
from __future__ import annotations

import os

import sys as _sys

NIGHT = "--night" in _sys.argv  # amendment 1: 2 workers and the normal 88% RAM stop
os.environ["TC_ANALOGS_WORKERS"] = "2" if NIGHT else "0"  # before any tc_analogs import

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import zoneinfo  # noqa: E402

import psutil  # noqa: E402

import run_v3_queue as Q  # noqa: E402  (scripts/ is on sys.path when this file is run)
from tc_analogs import v1  # noqa: E402
from tc_analogs import verify_v1 as V  # noqa: E402
from tc_analogs.paths import REPO_ROOT  # noqa: E402

assert v1.WORKERS == (2 if NIGHT else 0)
RAM_STOP = 88.0 if NIGHT else 80.0
v1.RAM_STOP_PERCENT = RAM_STOP
RESUME_BELOW, RESUME_HOLD_S = (75.0 if NIGHT else 70.0), 120
Q.LOCK = V.OUT / "queue.lock"
Q.LOG = V.OUT / "queue.log"
Q.RES = V.OUT / "resources.log"
ET = zoneinfo.ZoneInfo("America/New_York")
log = Q.log
TIMES = {"train": [], "eval": []}  # wall seconds of finished jobs (for the estimate)
MODELS = ("mse", "E")


def acquire_lock():
    others = set(V.OUT.parent.glob("*/queue.lock")) | set(REPO_ROOT.parent.glob("tc-analogs*/data/exports/*/queue.lock"))
    for other in sorted(others):
        if other.resolve() == Q.LOCK.resolve():
            continue
        pid = Q.lock_alive(other)
        if pid:
            sys.exit(f"another queue (PID {pid}) holds {other}; refusing to start")
    pid = Q.lock_alive(Q.LOCK)
    if pid and pid != os.getpid():
        sys.exit(f"this queue is already running (PID {pid})")
    if Q.LOCK.exists():
        log("replacing stale lock")
    Q.LOCK.write_text(str(os.getpid()))


def inputs_present():
    from tc_analogs import env_v2, v2

    need = [env_v2.enc_run(S) / "result.npz" for S in V.SEASONS] + [env_v2.OUT / f"fold_{S}.npz" for S in V.SEASONS]
    need += [v2.OUT / "tables.npz", V.PINNED / "mse_lr3e-4_s0" / "log.csv", V.PINNED / "mse_lr3e-4_s0" / "result.npz",
             V.PINNED / "E_s0" / "log.csv", V.PINNED / "E_s0" / "result.npz",
             V.PINNED / "pdal_lr1e-4_s0" / "result.npz"]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        sys.exit(f"inputs missing under {V.OUT.parent} (set TC_ANALOGS_PATHS?): {missing[:4]} ...")


def wait_pause_file():
    if not V.PAUSE_FILE.exists():
        return
    t0 = time.time()
    log(f"PAUSED: {V.PAUSE_FILE} exists; waiting until it is deleted")
    while V.PAUSE_FILE.exists():
        time.sleep(15)
    log(f"PAUSE file {V.PAUSE_FILE} deleted after {(time.time() - t0) / 60:.1f} min; resuming")


def wait_ram(why, start_limit=None):
    """Return when RAM has stayed below RESUME_BELOW for RESUME_HOLD_S (or, before a job, is below start_limit)."""
    if start_limit is not None and psutil.virtual_memory().percent < start_limit:
        return
    t0, below_since, said = time.time(), None, False
    while True:
        pct = psutil.virtual_memory().percent
        if pct < RESUME_BELOW:
            below_since = below_since or time.time()
            if time.time() - below_since >= RESUME_HOLD_S:
                break
        else:
            below_since = None
            if not said:
                log(f"waiting for RAM < {RESUME_BELOW}% for {RESUME_HOLD_S} s ({why}; now {pct:.1f}%)")
                said = True
        time.sleep(10)
    if time.time() - t0 > RESUME_HOLD_S + 15:
        log(f"RAM below {RESUME_BELOW}% for {RESUME_HOLD_S} s after {(time.time() - t0) / 60:.1f} min ({why})")


def run_job(mon, job, thunk, kind=None):
    """Run thunk until it returns, resuming after RAM stops and PAUSE-file stops. The job's queue-monitor peak
    spans every attempt (reset only on the first)."""
    attempt = 0
    t_job = time.time()
    while True:
        wait_pause_file()
        wait_ram(f"before {job}", start_limit=v1.RAM_STOP_PERCENT)
        log(f"start {job}" + (f" (resume {attempt})" if attempt else ""))
        if attempt == 0:
            mon.start_job(job)
        try:
            r = thunk()
        except v1.RamStop as e:
            attempt += 1
            v1.RAM_STOP_PERCENT = RAM_STOP  # undo the smoke test's forced limit (a no-op otherwise)
            log(f"PAUSE (RAM) {job}: {e}")
            wait_ram(f"RAM stop in {job}")
            continue
        except V.PauseStop as e:
            attempt += 1
            log(f"PAUSE (file) {job}: {e}")
            continue
        Q.job_peaks(mon, job)
        log(f"end {job}")
        if kind:
            TIMES[kind].append(time.time() - t_job)
        return r


def eta(remaining_train, remaining_eval):
    mt = sum(TIMES["train"]) / len(TIMES["train"]) if TIMES["train"] else 10 * 60
    me = sum(TIMES["eval"]) / len(TIMES["eval"]) if TIMES["eval"] else 2 * 60
    t = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=remaining_train * mt + remaining_eval * me + 300)
    return t.astimezone(ET).strftime("%a %H:%M ET"), mt / 60


def fold(mon, S):
    """The fold's two trained models and two product files; returns minutes per model run."""
    runs = []
    for model, fn in (("mse", V.train_mse), ("E", V.train_e)):
        t0 = time.time()
        done_before = (V.fold_dir(S) / model / "result.npz").exists()
        run_job(mon, f"f{S}_{model}", lambda S=S, fn=fn: fn(S), kind=None if done_before else "train")
        runs.append(f"{(time.time() - t0) / 60:.0f}")
    t0 = time.time()
    done_before = (V.fold_dir(S) / "pdal.npz").exists() and (V.fold_dir(S) / "intervals.npz").exists()
    run_job(mon, f"f{S}_pdal", lambda S=S: V.pdal_job(S))
    run_job(mon, f"f{S}_intervals", lambda S=S: V.interval_job(S))
    if not done_before:
        TIMES["eval"].append(time.time() - t0)
    return runs


def write_json(name, obj):
    (V.root() / name).write_text(json.dumps(obj, indent=1, default=float))


def amendment2(mon):
    """verify_rule.md amendment 2: 3 extra fold-2023 seeds of the MSE network and arm E (outputs in f2023_seeds/,
    nothing in f2023/ is touched); gate 2 uses amendment 1 step 2's thresholds and gate 3 the seed bands
    [min - 1, max + 1] kt. The judged fold-2023 run is the 2-worker run already in f2023/."""
    for name in ("mse", "E"):
        if not (V.fold_dir(2023) / name / "result.npz").exists():
            sys.exit(f"amendment 2 needs the amendment-1 fold-2023 {name} run in {V.fold_dir(2023)}")
    seeds = V.AMEND2_SEEDS
    for k, s in enumerate(seeds):
        runs = []
        for name, fn in (("mse", V.train_mse), ("E", V.train_e)):
            out = V.seeds_dir() / f"{name}_s{s}"
            t0 = time.time()
            done_before = (out / "result.npz").exists()
            run_job(mon, f"f2023_seed{s}_{name}", lambda fn=fn, s=s, out=out: fn(2023, seed=s, out=out),
                    kind=None if done_before else "train")
            runs.append(f"{(time.time() - t0) / 60:.0f}")
        left = len(seeds) - k - 1
        when, mt = eta(2 * left + 2 * 6, 6)
        log(f"PROGRESS amendment-2 seed {s} done: MSE, E; min per run {'/'.join(runs)}; {k + 1}/{len(seeds)} seeds; "
            f"est. finish if the gate passes {when}")
    bands, vals = V.seed_bands()
    write_json("amendment2_seed_bands.json", {"bands": bands, "seed_values": vals, "seeds": list(seeds)})
    log(f"amendment 2 seed bands: {json.dumps({'bands': bands, 'seed_values': vals})}")
    V.LOSS_TOL.update(V.AMENDMENT_TOL)
    V.BANDS = bands


def full(mon, amend2=False):
    if amend2:
        amendment2(mon)
    order = V.ORDER
    for k, S in enumerate(order):
        runs = fold(mon, S)
        left = len(order) - k - 1
        when, mt = eta(len(MODELS) * left, left)
        log(f"PROGRESS fold {S} done: models MSE, E + PDAL kNN, intervals; min per run {'/'.join(runs)}; "
            f"{(k + 1) * len(MODELS)}/{len(order) * len(MODELS)} models done; mean train run {mt:.1f} min; "
            f"est. finish {when}")
        if S == 2023:
            ok, det = V.gate_2023()
            write_json("gates_2023_amendment2.json" if amend2 else "gates_2023.json", det)
            log(f"fold-2023 gates{' (amendment 2)' if amend2 else ''}: {'PASS' if ok else 'FAIL'} "
                f"{json.dumps(det, default=float)}")
            if amend2 and not ok:
                log("STOP: amendment 2 gate failed; verification closes as untested (no other fold is run)")
                return False
            if not ok and det["gates"]["1_hard"] and det["gates"]["3_bands"] and not det["gates"]["2_loop"]:
                V.LOSS_TOL.update(V.AMENDMENT_TOL)
                ok, det = V.gate_2023()
                write_json("gates_2023_amendment.json", det)
                log(f"amendment 1 step 2 (loss threshold = pinned seed spread 18.9% / 18.5%): "
                    f"{'PASS' if ok else 'FAIL'} {json.dumps(det, default=float)}")
            if not ok:
                log("STOP: a fold-2023 implementation gate failed; the other folds are not run")
                return False
    ok, det = V.interval_check()
    det["pass"] = ok
    write_json("interval_check.json", det)
    log(f"comparison-3 reproduction check: {'PASS' if ok else 'FAIL'} {json.dumps(det)}")
    if not ok:
        log("STOP: the interval products do not reproduce explore_v1; the report is not run")
        return False
    from tc_analogs import verify_v1_report as R

    run_job(mon, "report", R.main)
    log("verification v1 finished")
    return True


def smoke(mon):
    """Small data (12 training storms, 3 held-out, k = 5), 3 MSE epochs and 2 E epochs: a forced RAM stop inside
    the MSE training (resume from last.pt), a PAUSE file created inside arm E's epoch 1 (deleted by a timer), the
    PDAL and interval products for fold 2023, the gate and report code on these outputs (their values are not
    meaningful), then a 90 s full-data MSE run to time an epoch."""
    root = V.OUT / "smoke"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    saved = (V.MSE_EPOCHS, V.K, V.E_EPOCHS, V.PAUSE_FILE)
    V.RUN_ROOT, V.SMOKE_LIMIT, V.MSE_EPOCHS, V.K, V.E_EPOCHS = root, (12, 3), 3, 5, 2
    V.PAUSE_FILE = root / "PAUSE"
    t0 = time.time()
    try:
        calls = {"ram": 0, "pause": 0}

        def ram_trigger():  # after epoch 1's last.pt: the limit drops to 1%, so the next RAM check raises RamStop
            if not calls["ram"] and (V.fold_dir(2023) / "mse" / "last.pt").exists():
                calls["ram"] = 1
                v1.RAM_STOP_PERCENT = 1.0

        def pause_trigger():  # PAUSE appears during epoch 1; a timer deletes it 60 s later
            calls["pause"] += 1
            if calls["pause"] == 3:
                V.PAUSE_FILE.write_text("smoke")
                threading.Timer(60, lambda: V.PAUSE_FILE.unlink(missing_ok=True)).start()

        log("smoke: forced RAM stop inside the MSE run after epoch 1, then resume from last.pt")
        run_job(mon, "smoke f2023_mse RAM stop", lambda: V.train_mse(2023, monitor=ram_trigger))
        log("smoke: PAUSE file created inside arm E's epoch 1 (deleted by a timer after 60 s)")
        run_job(mon, "smoke f2023_E PAUSE", lambda: V.train_e(2023, monitor=pause_trigger))
        run_job(mon, "smoke f2023_pdal", lambda: V.pdal_job(2023))
        run_job(mon, "smoke f2023_intervals", lambda: V.interval_job(2023))
        ev = {m: (V.fold_dir(2023) / m / "events.log").read_text() if (V.fold_dir(2023) / m / "events.log").exists()
              else "" for m in MODELS}
        log("smoke events: " + " | ".join(f"{m}: {ln}" for m, t in ev.items() for ln in t.strip().splitlines()))
        if not (calls["ram"] and calls["pause"] >= 3 and "> 1.0%" in ev["mse"] and "resumed after epoch" in ev["mse"]
                and "PAUSE file after epoch" in ev["E"] and "resumed after epoch" in ev["E"]):
            log("smoke: WARNING the forced stops did not both happen")
        ok, det = V.gate_2023()
        write_json("gates_2023.json", det)
        log(f"smoke gate code ran (values not meaningful on smoke data): {'PASS' if ok else 'FAIL'}")
        ok, det = V.interval_check(seasons=(2023,))
        det["pass"] = ok
        write_json("interval_check.json", det)
        from tc_analogs import verify_v1_report as R

        run_job(mon, "smoke report", lambda: R.main(seasons=(2023,), root=root))
        V.SMOKE_LIMIT, V.MSE_EPOCHS, V.K = None, saved[0], saved[1]
        stats = run_job(mon, "smoke full-data MSE timing",
                        lambda: V.train_mse(2023, max_seconds=90, out=root / "timing"))
        lc = (root / "timing" / "log.csv").read_text().splitlines()
        log(f"smoke timing (90 s, full fold-2023 data): {stats}; {lc[-1]}")
    finally:
        V.RUN_ROOT, V.SMOKE_LIMIT = None, None
        V.MSE_EPOCHS, V.K, V.E_EPOCHS, V.PAUSE_FILE = saved
        v1.RAM_STOP_PERCENT = RAM_STOP
    log(f"smoke done in {time.time() - t0:.0f} s; peak system RAM {mon.peak['sys']:.1f}%")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--smoke_then_full", action="store_true")
    p.add_argument("--night", action="store_true", help="amendment 1: 2 workers, 88%% RAM stop")
    p.add_argument("--amendment2", action="store_true", help="amendment 2: 3 extra fold-2023 seeds set gate-3 bands")
    args = p.parse_args()
    inputs_present()
    V.OUT.mkdir(parents=True, exist_ok=True)
    acquire_lock()
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    mon = Q.Monitor()
    mon.start()
    t0 = time.time()
    try:
        if args.smoke or args.smoke_then_full:
            smoke(mon)
        if not args.smoke:
            full(mon, amend2=args.amendment2)
    except Exception as e:
        log(f"FAILED: {type(e).__name__}: {e}")
        raise
    finally:
        mon.stop.set()
        mon.join()
        log(f"queue exit after {(time.time() - t0) / 3600:.2f} h; peaks: system RAM {mon.peak['sys']:.1f}%, "
            f"tree {mon.peak['tree']:.2f} GB")
        Q.LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
