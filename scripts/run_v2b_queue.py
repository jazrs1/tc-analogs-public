#!/usr/bin/env python
"""Version 2 follow-up queue (tc_analogs.v2b): one job at a time, BelowNormal priority, behind a lock, RAM gating
and resource logging exactly as scripts/run_v2_queue.py.

    .venv\\Scripts\\python.exe scripts\\run_v2b_queue.py --smoke_then_full

Smoke: PDAL with the cosine schedule for SMOKE_S1 s, then the same run resumed for SMOKE_S2 s (scheduler state
reload), then arm E for SMOKE_S3 s; the full queue starts only if the smoke's peak system RAM stayed under 80%.

Order: MSE lr grid (seed 0), PDAL lr grid (seed 0), MSE seeds 1-2 and PDAL seeds 1-2 at each kind's best lr,
frozen features, arm E seeds 0-2 (L1, the recipe), arm E_mse seeds 0-2 (MSE loss, last so it is what a short night
drops), then the report (tc_analogs.v2b_report). last.pt is deleted once a job's result.npz exists.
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

from tc_analogs import v1, v2, v2b

LOCK = v2b.OUT / "queue.lock"
LOG = v2b.OUT / "queue.log"
RES = v2b.OUT / "resources.log"
SMOKE_LIMIT = 80.0
RESUME_BELOW = 75.0
MAX_WAIT_S = 2 * 3600
MAX_PAUSES = 3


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
    for other in (v2.OUT / "queue.lock", LOCK):
        pid = lock_alive(other)
        if pid:
            sys.exit(f"another queue (PID {pid}) holds {other}; refusing to start")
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


SMOKE_S1, SMOKE_S2, SMOKE_S3 = 90, 30, 60


def jobs():
    """(name, thunk) in queue order; seeds 1-2 resolve the best lr when they start."""
    out = []
    for kind in ("mse", "pdal"):
        for lr in v2b.LRS:
            out.append((v2b.job_name(kind, lr, 0), lambda kind=kind, lr=lr: v2b.run_tuned(kind, lr, 0)))
    for kind in ("mse", "pdal"):
        for s in (1, 2):
            out.append((f"{kind}_best_s{s}", lambda kind=kind, s=s: v2b.run_tuned(kind, v2b.best_lr(kind)[0], s)))
    out.append(("frozen", v2b.frozen_embeddings))
    for loss, tag in (("l1", "E"), ("mse", "E_mse")):
        for s in (0, 1, 2):
            out.append((f"{tag}_s{s}", lambda loss=loss, tag=tag, s=s: v2b.train_e(f"{tag}_s{s}", s, loss=loss)))
    return out


def job_peaks(mon, job):
    gpu = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    line = (f"{stamp()}  {job}  PEAK system RAM {mon.job_peak['sys']:.1f}%  tree {mon.job_peak['tree']:.2f} GB  "
            f"GPU {gpu:.2f} GB")
    with open(RES, "a") as f:
        f.write(line + "\n")
    return gpu


def cleanup():
    for d in v2b.OUT.iterdir():
        if d.is_dir() and (d / "result.npz").exists() and (d / "last.pt").exists():
            (d / "last.pt").unlink()


def smoke(mon):
    out = v2b.OUT / "smoke"
    shutil.rmtree(out, ignore_errors=True)
    t0 = time.time()
    mon.start_job("smoke")
    log(f"smoke 1: pdal lr 3e-4 cosine, {SMOKE_S1} s")
    s1 = v2.train("smoke_pdal", "pdal", 0, lr=3e-4, epochs=v2b.FU_EPOCHS, patience=v2b.FU_PATIENCE,
                  schedule="cosine", out=out / "pdal", max_seconds=SMOKE_S1)
    log(f"smoke 2: resume the same run, {SMOKE_S2} s")
    s2 = v2.train("smoke_pdal", "pdal", 0, lr=3e-4, epochs=v2b.FU_EPOCHS, patience=v2b.FU_PATIENCE,
                  schedule="cosine", out=out / "pdal", max_seconds=SMOKE_S2)
    log(f"smoke 3: arm E, {SMOKE_S3} s")
    s3 = v2b.train_e("smoke_E", 0, out=out / "E", max_seconds=SMOKE_S3)
    gpu = job_peaks(mon, "smoke")
    log(f"smoke done in {time.time() - t0:.0f} s: {json.dumps([s1, s2, s3])}; peak system RAM "
        f"{mon.job_peak['sys']:.1f}%, tree {mon.job_peak['tree']:.2f} GB, GPU {gpu:.2f} GB")
    return mon.job_peak["sys"]


def full(mon):
    for job, thunk in jobs():
        if not wait_for_ram(f"before {job}"):
            log(f"STOP: RAM stayed >= {RESUME_BELOW}% for {MAX_WAIT_S} s before {job}")
            return False
        for attempt in range(MAX_PAUSES + 1):
            try:
                log(f"start {job}" + (f" (resume {attempt})" if attempt else ""))
                mon.start_job(job)
                thunk()
                job_peaks(mon, job)
                log(f"end {job}")
                cleanup()
                break
            except v1.RamStop as e:
                log(f"PAUSE {job}: {e}")
                if attempt == MAX_PAUSES or not wait_for_ram(f"pause in {job}"):
                    log(f"STOP: {job} paused {attempt + 1} times or RAM did not recover")
                    return False
    for kind in ("mse", "pdal"):
        lr, sel = v2b.best_lr(kind)
        log(f"best lr {kind}: {lr} (selection MAE {json.dumps({str(k): round(v, 3) for k, v in sel.items()})})")
    mon.start_job("report")
    from tc_analogs import v2b_report  # imported last: written while the jobs run

    v2b_report.main()
    log("queue finished")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--smoke_then_full", action="store_true")
    args = p.parse_args()
    v2b.OUT.mkdir(parents=True, exist_ok=True)
    acquire_lock()
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    mon = Monitor()
    mon.start()
    t0 = time.time()
    try:
        if args.smoke or args.smoke_then_full:
            peak = smoke(mon)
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
    except Exception as e:  # logged, so a crash is visible in queue.log
        log(f"FAILED: {type(e).__name__}: {e}")
        raise
    finally:
        mon.stop.set()
        mon.join()
        log(f"queue exit after {(time.time() - t0) / 3600:.2f} h; night peaks: system RAM {mon.peak['sys']:.1f}%, "
            f"tree {mon.peak['tree']:.2f} GB")
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
