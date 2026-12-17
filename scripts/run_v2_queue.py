#!/usr/bin/env python
"""Version 2 queue: one job at a time, BelowNormal priority, behind a lock, with RAM gating and resource logging.

    .venv\\Scripts\\python.exe scripts\\run_v2_queue.py --smoke_then_full   # smoke test, then the full queue if
                                                                         # its peak system RAM stayed under 80%
    .venv\\Scripts\\python.exe scripts\\run_v2_queue.py --smoke             # smoke test only
    .venv\\Scripts\\python.exe scripts\\run_v2_queue.py                     # full queue (resumes; skips done jobs)

Refuses to start while the Version 1 queue's lock (<exports>/pdal_v1/queue.lock) belongs to a live process, or
another V2 queue holds <exports>/pdal_v2/queue.lock.

RAM rules: before each job, wait until system RAM < RESUME_BELOW % (up to MAX_WAIT_S, else stop). A job that
crosses 88% stops cleanly (tc_analogs.v1.RamStop, last.pt kept); the queue then pauses until RAM < RESUME_BELOW %
and resumes the job, at most MAX_PAUSES times per job. resources.log gets a line every 30 s (system RAM %, this
process tree's RSS, GPU allocated/reserved/peak) and per-job peaks.

Order: tables; PDAL lam=1 seeds 0-2; MSE seeds 0-2; PDAL lam=0.5 seed 0; PDAL lam=2 seed 0; frozen; baselines;
then the report (tc_analogs.v2_report).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from datetime import datetime, timezone

import psutil
import torch

from tc_analogs import v1, v2

LOCK = v2.OUT / "queue.lock"
LOG = v2.OUT / "queue.log"
RES = v2.OUT / "resources.log"
SMOKE_LIMIT = 80.0
RESUME_BELOW = 75.0
MAX_WAIT_S = 2 * 3600
MAX_PAUSES = 3
JOBS = ([("tables", None, None, None)]
        + [(f"pdal_l1_s{s}", "pdal", s, 1.0) for s in (0, 1, 2)]
        + [(f"mse_s{s}", "mse", s, None) for s in (0, 1, 2)]
        + [("pdal_l0.5_s0", "pdal", 0, 0.5), ("pdal_l2_s0", "pdal", 0, 2.0),
           ("frozen", None, None, None), ("baselines", None, None, None)])


def stamp():
    return f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z"


def log(msg):
    line = f"{stamp()}  {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def lock_alive(path):
    if not path.exists():
        return None
    try:
        pid = int(path.read_text().strip())
    except ValueError:
        return None
    return pid if psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower() else None


def acquire_lock():
    pid = lock_alive(v1.OUT / "queue.lock")
    if pid:
        sys.exit(f"the Version 1 queue (PID {pid}) is still running; refusing to start")
    pid = lock_alive(LOCK)
    if pid:
        sys.exit(f"another V2 queue (PID {pid}) holds {LOCK}; refusing to start")
    if LOCK.exists():
        log("replacing stale lock")
    LOCK.write_text(str(os.getpid()))


class Monitor(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.job = "-"
        self.peak = {"sys": 0.0, "tree": 0.0}
        self.job_peak = {"sys": 0.0, "tree": 0.0}
        self.stop = threading.Event()

    def start_job(self, job):
        self.job, self.job_peak = job, {"sys": 0.0, "tree": 0.0}
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def sample(self):
        me = psutil.Process()
        try:
            tree = me.memory_info().rss + sum(k.memory_info().rss for k in me.children(recursive=True))
        except psutil.Error:
            tree = me.memory_info().rss
        sys_pct = psutil.virtual_memory().percent
        for d in (self.peak, self.job_peak):
            d["sys"], d["tree"] = max(d["sys"], sys_pct), max(d["tree"], tree / 1e9)
        return sys_pct, tree / 1e9

    def gpu(self):
        if not torch.cuda.is_available():
            return "gpu n/a"
        return (f"gpu alloc {torch.cuda.memory_allocated() / 1e9:.2f} reserved {torch.cuda.memory_reserved() / 1e9:.2f}"
                f" peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    def run(self):  # peaks sampled every 2 s (evaluation passes spike briefly); a log line every 30 s
        i = 0
        while not self.stop.is_set():
            sys_pct, tree = self.sample()
            if i % 15 == 0:
                with open(RES, "a") as f:
                    f.write(f"{stamp()}  {self.job}  system RAM {sys_pct:.1f}%  tree {tree:.2f} GB  {self.gpu()}\n")
            i += 1
            self.stop.wait(2.0)


def wait_for_ram(why):
    t0 = time.time()
    while psutil.virtual_memory().percent >= RESUME_BELOW:
        if time.time() - t0 > MAX_WAIT_S:
            return False
        time.sleep(60)
    if time.time() - t0 > 1:
        log(f"RAM back under {RESUME_BELOW}% after {time.time() - t0:.0f} s ({why})")
    return True


def run_job(mon, job, kind, seed, lam, **kw):
    mon.start_job(job)
    if job == "tables":
        v2.tables()
    elif job == "frozen":
        v2.frozen()
    elif job == "baselines":
        v2.baselines()
    else:
        return v2.train(job, kind, seed, lam=lam if lam is not None else 1.0, **kw)


def job_peaks(mon, job):
    gpu = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    line = (f"{stamp()}  {job}  PEAK system RAM {mon.job_peak['sys']:.1f}%  tree {mon.job_peak['tree']:.2f} GB  "
            f"GPU {gpu:.2f} GB")
    with open(RES, "a") as f:
        f.write(line + "\n")
    return gpu


def smoke(mon, seconds):
    out = v2.OUT / "smoke"
    shutil.rmtree(out, ignore_errors=True)
    log(f"smoke: pdal lam=1 seed 0, {seconds} s training budget")
    t0 = time.time()
    stats = run_job(mon, "smoke", "pdal", 0, 1.0, out=out, max_seconds=seconds)
    gpu = job_peaks(mon, "smoke")
    log(f"smoke done in {time.time() - t0:.0f} s: {json.dumps(stats)}; peak system RAM {mon.job_peak['sys']:.1f}%, "
        f"tree {mon.job_peak['tree']:.2f} GB, GPU {gpu:.2f} GB")
    return mon.job_peak["sys"]


def full(mon):
    from tc_analogs import v2_report

    for job, kind, seed, lam in JOBS:
        if not wait_for_ram(f"before {job}"):
            log(f"STOP: RAM stayed >= {RESUME_BELOW}% for {MAX_WAIT_S} s before {job}")
            return False
        for attempt in range(MAX_PAUSES + 1):
            try:
                log(f"start {job}" + (f" (resume {attempt})" if attempt else ""))
                run_job(mon, job, kind, seed, lam)
                job_peaks(mon, job)
                log(f"end {job}")
                break
            except v1.RamStop as e:
                log(f"PAUSE {job}: {e}")
                if attempt == MAX_PAUSES or not wait_for_ram(f"pause in {job}"):
                    log(f"STOP: {job} paused {attempt + 1} times or RAM did not recover")
                    return False
    mon.start_job("report")
    v2_report.main()
    log("queue finished")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--smoke_then_full", action="store_true")
    p.add_argument("--smoke_seconds", type=int, default=150)
    args = p.parse_args()
    v2.OUT.mkdir(parents=True, exist_ok=True)
    acquire_lock()
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    mon = Monitor()
    mon.start()
    t0 = time.time()
    try:
        if args.smoke or args.smoke_then_full:
            peak = smoke(mon, args.smoke_seconds)
            if args.smoke_then_full:
                if peak < SMOKE_LIMIT:
                    log(f"smoke peak system RAM {peak:.1f}% < {SMOKE_LIMIT}%: starting the full queue")
                    full(mon)
                else:
                    log(f"NOT STARTING the full queue: smoke peak system RAM {peak:.1f}% >= {SMOKE_LIMIT}%")
        else:
            full(mon)
    except v1.RamStop as e:
        log(f"STOPPED: {e}")
    finally:
        mon.stop.set()
        mon.join()
        log(f"queue exit after {(time.time() - t0) / 3600:.2f} h; night peaks: system RAM {mon.peak['sys']:.1f}%, "
            f"tree {mon.peak['tree']:.2f} GB")
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
