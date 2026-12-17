#!/usr/bin/env python
"""Run the Version 1 jobs strictly one at a time, at BelowNormal priority, behind a lock file.

    .venv\\Scripts\\python.exe scripts\\run_v1_queue.py --smoke   # ~3 min of arm A seed 0 into <exports>/pdal_v1/smoke
    .venv\\Scripts\\python.exe scripts\\run_v1_queue.py           # A s0-2, B s0-2, C, D, then the report

Lock: <exports>/pdal_v1/queue.lock holds this process's PID. A second queue refuses to start while that PID is
alive; a lock left by a dead process is replaced. Jobs run in this process, sequentially, so no two ever overlap;
finished jobs (result.npz) are skipped and an interrupted training job resumes from its last.pt. If system RAM
goes above 88% the running job stops cleanly and the queue exits (rerun to resume).

Monitoring: a background thread samples every 2 s the RSS of this process plus all its children (the DataLoader
workers), and system RAM %; the summary and torch's peak GPU allocation are printed and appended to queue.log.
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

from tc_analogs import v1, v1_report

LOCK = v1.OUT / "queue.lock"
LOG = v1.OUT / "queue.log"
JOBS = [("train", "A", 0), ("train", "A", 1), ("train", "A", 2), ("train", "B", 0), ("train", "B", 1),
        ("train", "B", 2), ("frozen", None, None), ("ensemble", None, None)]


def log(msg):
    line = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z  {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def acquire_lock():
    if LOCK.exists():
        try:
            pid = int(LOCK.read_text().strip())
        except ValueError:
            pid = None
        if pid and psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower():
            sys.exit(f"another queue (PID {pid}) holds {LOCK}; refusing to start")
        log(f"replacing stale lock (PID {pid})")
    LOCK.write_text(str(os.getpid()))


class Monitor(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak_tree_gb = self.peak_sys_pct = 0.0
        self.max_children = 0
        self.stop = threading.Event()

    def run(self):
        me = psutil.Process()
        while not self.stop.is_set():
            try:
                kids = me.children(recursive=True)
                rss = me.memory_info().rss + sum(k.memory_info().rss for k in kids if k.is_running())
                self.peak_tree_gb = max(self.peak_tree_gb, rss / 1e9)
                self.max_children = max(self.max_children, len(kids))
            except psutil.Error:
                pass
            self.peak_sys_pct = max(self.peak_sys_pct, psutil.virtual_memory().percent)
            self.stop.wait(2.0)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--smoke", action="store_true", help="about 3 minutes of arm A seed 0, then stop")
    p.add_argument("--smoke_seconds", type=int, default=150, help="training budget of the smoke run")
    args = p.parse_args()
    v1.OUT.mkdir(parents=True, exist_ok=True)
    acquire_lock()
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)  # DataLoader workers inherit it
    mon = Monitor()
    mon.start()
    t0 = time.time()
    try:
        if args.smoke:
            smoke = v1.OUT / "smoke"
            shutil.rmtree(smoke, ignore_errors=True)
            log(f"smoke: arm A seed 0, {args.smoke_seconds} s training budget, into {smoke}")
            stats = v1.train("A", 0, out=smoke, max_seconds=args.smoke_seconds)
            log(f"smoke done in {time.time() - t0:.0f} s: {json.dumps(stats)}")
        else:
            for cmd, arm, seed in JOBS:
                log(f"start {cmd} {arm or ''}{'' if seed is None else f' seed {seed}'}")
                {"train": lambda: v1.train(arm, seed), "frozen": v1.frozen, "ensemble": v1.ensemble}[cmd]()
                log(f"end {cmd} {arm or ''}{'' if seed is None else f' seed {seed}'}")
            v1_report.main()
            log(f"queue finished in {(time.time() - t0) / 3600:.2f} h")
    except v1.RamStop as e:
        log(f"STOPPED: {e}")
    finally:
        mon.stop.set()
        mon.join()
        gpu = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        log(f"peak RAM: process tree {mon.peak_tree_gb:.2f} GB (max {mon.max_children} child processes), "
            f"system {mon.peak_sys_pct:.1f}% of {psutil.virtual_memory().total / 1e9:.1f} GB; "
            f"peak GPU allocated {gpu:.2f} GB")
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
