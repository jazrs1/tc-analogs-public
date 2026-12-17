#!/usr/bin/env python
"""Coverage of the SHIPS developmental database (CIRA, 7-day files) for the analog storms, 2017-2025.

    .venv\\Scripts\\python.exe scripts\\ships_coverage.py

Reads <scratch>/ships/lsdiag{a,e}_1982_2025_sat_ts_7day.txt (downloaded from
https://rammb-data.cira.colostate.edu/ships/data/{AL,EP}/). For every case (one per 6-hourly synoptic time) it records
the ATCF ID, the time, and whether each candidate predictor is present (not 9999) at t = 0 only; no other lead
time is read. Compared with configs/analog_splits.json by storm ID only: no window, image or label of any split is
read. Writes docs/results/ships_coverage.json and prints the tables.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict

from tc_analogs.paths import CONFIGS, PATHS, REPO_ROOT

FILES = {"AL": PATHS.scratch / "ships" / "lsdiaga_1982_2025_sat_ts_7day.txt",
         "EP": PATHS.scratch / "ships" / "lsdiage_1982_2025_sat_ts_7day.txt"}
FIELDS = ("VMAX", "SHDC", "SHRD", "RSST", "DSST", "NSST", "SSST", "COHC", "NOHC", "SOHC", "RHMD", "VMPI")
T0 = slice(10, 15)  # the t = 0 column (columns are 5 characters: -12, -6, 0, 6, ...)
ID = re.compile(r"\b([A-Z]{2}\d{6})\b")


def scan(path, years=range(2017, 2026)):
    """Yield (atcf_id, yymmddhh, {field: present at t=0}) for each case of `years`."""
    cur, keep = None, False
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            label = line[156:160]
            if label == "HEAD":
                m = ID.search(line)
                atcf = m.group(1) if m else ""
                keep = atcf[-4:].isdigit() and int(atcf[-4:]) in years
                tok = line.split()
                cur = (atcf, tok[1] + tok[2], {}) if keep else None
            elif label == "LAST":
                if cur is not None:
                    yield cur
                cur = None
            elif keep and cur is not None and label in FIELDS:
                cur[2][label] = line[T0].strip() not in ("9999", "")


def main():
    splits = json.loads((CONFIGS / "analog_splits.json").read_text())
    split_of = {s: k for k in ("train", "val", "test") for s in splits[k]}
    cases = defaultdict(lambda: {"cases": 0, "storms": set(), **{f: 0 for f in FIELDS}})
    storm_cases = defaultdict(int)
    for basin, path in FILES.items():
        for atcf, _, have in scan(path):
            if atcf[:2] != basin:
                continue
            row = cases[(basin, int(atcf[-4:]))]
            row["cases"] += 1
            row["storms"].add(atcf)
            for f in FIELDS:
                row[f] += bool(have.get(f))
            storm_cases[atcf] += 1
    out = {"per_year": {}, "per_split": {}}
    print("| Basin | Year | SHIPS cases | storms | " + " | ".join(f"{f} % at t=0" for f in FIELDS) + " |")
    for (b, y), r in sorted(cases.items()):
        pct = {f: round(100 * r[f] / r["cases"], 1) for f in FIELDS}
        out["per_year"][f"{b}{y}"] = {"cases": r["cases"], "storms": len(r["storms"]), "pct_present": pct}
        print(f"| {b} | {y} | {r['cases']} | {len(r['storms'])} | " + " | ".join(str(pct[f]) for f in FIELDS) + " |")
    for k in ("train", "val", "test"):
        for b in ("AL", "EP"):
            ids = [s for s in splits[k] if s.startswith(b)]
            missing = sorted(s for s in ids if storm_cases.get(s, 0) == 0)
            out["per_split"][f"{k}_{b}"] = {"storms": len(ids), "in_ships": len(ids) - len(missing), "missing": missing}
            print(f"{k} {b}: {len(ids) - len(missing)}/{len(ids)} storms have SHIPS cases; missing {missing}")
    json.dump(out, open(REPO_ROOT / "docs" / "results" / "ships_coverage.json", "w"), indent=1)


if __name__ == "__main__":
    main()
