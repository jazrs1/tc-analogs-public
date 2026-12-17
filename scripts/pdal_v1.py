#!/usr/bin/env python
"""Version 1 jobs, one at a time (normally driven by scripts/run_v1_queue.py, which holds the lock).

    .venv\\Scripts\\python.exe scripts\\pdal_v1.py train --arm A --seed 0
    .venv\\Scripts\\python.exe scripts\\pdal_v1.py frozen      # arm C
    .venv\\Scripts\\python.exe scripts\\pdal_v1.py ensemble    # arm D
    .venv\\Scripts\\python.exe scripts\\pdal_v1.py report

See tc_analogs.v1 for the method and the safety rules; outputs under <exports>/pdal_v1/ (configs/paths.yaml).
"""
import argparse

from tc_analogs import v1, v1_report

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--arm", choices=("A", "B"), required=True)
    t.add_argument("--seed", type=int, required=True)
    sub.add_parser("frozen")
    sub.add_parser("ensemble")
    sub.add_parser("report")
    a = p.parse_args()
    {"train": lambda: v1.train(a.arm, a.seed), "frozen": v1.frozen, "ensemble": v1.ensemble,
     "report": v1_report.main}[a.cmd]()
