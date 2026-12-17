#!/usr/bin/env python
"""Leave-one-season-out queue (tc_analogs.env_v2), then optionally the exploration jobs (tc_analogs.explore_v1):
one job at a time, BelowNormal priority, behind a lock (refuses if any other tc-analogs queue lock is alive), RAM
gating and resource logging as scripts/run_v3_queue.py (whose Monitor / wait_for_ram are reused).

    set TC_ANALOGS_WORKERS=0  (when RAM is tight)
    .venv/Scripts/python.exe scripts/run_env_v2_queue.py --smoke_then_full [--explore]

Smoke: the fold-2023 encoder for SMOKE_S1 s, resumed for SMOKE_S2 s, a 2-candidate GBT grid fit; the full queue
starts only if the smoke's peak system RAM stayed under 80%.
Full: encoder and fold for 2023 first, then the rule's implementation gates (stop if any fails); the other six
seasons' encoders and folds; the report. --explore then runs the three 24 h-history encoders and the exploration
analysis and report.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import psutil

import run_v3_queue as Q  # scripts/ is on sys.path when this file is run
from tc_analogs import env_v2, v1

Q.LOCK = env_v2.OUT / "queue.lock"
Q.LOG = env_v2.OUT / "queue.log"
Q.RES = env_v2.OUT / "resources.log"
SMOKE_S1, SMOKE_S2 = 60, 30
log = Q.log


def acquire_lock():
    for other in sorted(env_v2.OUT.parent.glob("*/queue.lock")):
        if other == Q.LOCK:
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


def run_job(mon, job, thunk):
    if not Q.wait_for_ram(f"before {job}"):
        log(f"STOP: RAM stayed >= {Q.RESUME_BELOW}% for {Q.MAX_WAIT_S} s before {job}")
        return False
    for attempt in range(Q.MAX_PAUSES + 1):
        try:
            log(f"start {job}" + (f" (resume {attempt})" if attempt else ""))
            mon.start_job(job)
            thunk()
            Q.job_peaks(mon, job)
            log(f"end {job}")
            return True
        except v1.RamStop as e:
            log(f"PAUSE {job}: {e}")
            if attempt == Q.MAX_PAUSES or not Q.wait_for_ram(f"pause in {job}"):
                log(f"STOP: {job} paused {attempt + 1} times or RAM did not recover")
                return False
    return False


def smoke(mon):
    import numpy as np

    from tc_analogs import encoder

    root = env_v2.OUT / "smoke"
    shutil.rmtree(root, ignore_errors=True)
    t0 = time.time()
    mon.start_job("smoke")
    tr_ids, va_ids = v1.splits()
    train = [i for i in tr_ids + va_ids if int(i[-4:]) != 2023]
    log(f"smoke 1: fold-2023 encoder for {SMOKE_S1} s")
    s = [encoder.train_encoder(root / "enc", train, fixed_epochs=12, max_seconds=SMOKE_S1)]
    log(f"smoke 2: resume for {SMOKE_S2} s")
    s.append(encoder.train_encoder(root / "enc", train, fixed_epochs=12, max_seconds=SMOKE_S2))
    log("smoke 3: GBT grid fit on random data")
    g = env_v2.GRID2
    env_v2.GRID2 = {"learning_rate": [0.1], "max_iter": [100], "max_depth": [2, 3]}
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(500, 30)), rng.normal(size=500)
    env_v2.tuned2("reg", X, y, rng.integers(0, 40, 500))
    env_v2.tuned2("clf", X, y > 1, rng.integers(0, 40, 500))
    env_v2.GRID2 = g
    gpu = Q.job_peaks(mon, "smoke")
    log(f"smoke done in {time.time() - t0:.0f} s: {json.dumps(s)}; peak system RAM {mon.job_peak['sys']:.1f}%, "
        f"tree {mon.job_peak['tree']:.2f} GB, GPU {gpu:.2f} GB")
    return mon.job_peak["sys"]


def full(mon, explore=False):
    order = (2023,) + tuple(S for S in env_v2.SEASONS if S != 2023)
    for S in order:
        if not run_job(mon, f"enc_{S}", lambda S=S: env_v2.encoder_job(S)):
            return False
        if not run_job(mon, f"fold_{S}", lambda S=S: env_v2.fold_job(S)):
            return False
        if S == 2023:
            ok, det = env_v2.gate_2023()
            log(f"fold-2023 gates: {'PASS' if ok else 'FAIL'} {json.dumps({k: v for k, v in det.items() if not k.startswith('loss_')})}; "
                f"train-loss rel diff max {det['loss_rel_diff_max']:.3f}")
            if not ok:
                log("STOP: a fold-2023 implementation gate failed; the other folds are not run")
                return False
    if not run_job(mon, "report", env_v2.report):
        return False
    log("env v2 finished")
    if explore:
        from tc_analogs import explore_v1  # imported last

        for seed in (0, 1, 2):
            if not run_job(mon, f"hist24_s{seed}", lambda seed=seed: explore_v1.encoder_job(seed)):
                return False
        if not run_job(mon, "explore", explore_v1.main):
            return False
        log("exploration finished")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--smoke_then_full", action="store_true")
    p.add_argument("--explore", action="store_true")
    args = p.parse_args()
    env_v2.OUT.mkdir(parents=True, exist_ok=True)
    acquire_lock()
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    mon = Q.Monitor()
    mon.start()
    t0 = time.time()
    try:
        if args.smoke or args.smoke_then_full:
            peak = smoke(mon)
            if args.smoke_then_full:
                if peak < Q.SMOKE_LIMIT:
                    log(f"smoke peak system RAM {peak:.1f}% < {Q.SMOKE_LIMIT}%: starting the full queue")
                    full(mon, args.explore)
                else:
                    log(f"NOT STARTING the full queue: smoke peak system RAM {peak:.1f}% >= {Q.SMOKE_LIMIT}%")
        else:
            full(mon, args.explore)
    except v1.RamStop as e:
        log(f"STOPPED: {e}")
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
