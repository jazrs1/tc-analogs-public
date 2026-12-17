"""SHIPS environmental predictors at the anchor time t, matched to analog windows (docs/results/env_analogs_scope.md).

Source: CIRA SHIPS developmental database, 7-day files <scratch>/ships/lsdiag{a,e}_1982_2025_sat_ts_7day.txt.
One case per storm per 6-hourly synoptic time; each predictor line holds values at -12, -6, 0, +6, ... +168 h
in 5-character columns, the field name in characters 157-160, 9999 = missing.

LEAKAGE RULE. The developmental file holds analysis values along the best track at future lead times. Only the
t = 0 column (characters 11-15) is ever read: every value goes through `_value(line, lead)`, which refuses any lead
other than 0, and `parse(..., lead=...)` refuses a non-zero lead too (tests/test_environment.py).

Years: 2017-2023 by default. The 2024-2025 test years are refused unless final_test_run=True; `load` never reads
them, and `load_test(final_test_run=True)` is the only path that does (called only by tc_analogs.final_run in test
mode, --split test --final-test-run; never cached). Matching is by storm ID and exact synoptic time; there is no interpolation (off-synoptic anchors get NaN).
Missing values stay NaN: callers drop incomplete windows from the environment arms and never impute.

Predictors (physical units):
  shear   SHDC / 10   850-200 hPa shear, vortex removed, 0-500 km (kt)
  sst     DSST / 10   daily Reynolds SST (deg C)
  ohc     COHC        climatological ocean heat content (kJ cm-2); NOHC (real-time NCODA) as a sensitivity,
                      because NOHC is absent for 2025 and partial for 2024 in the SHIPS file
  rh_mid  RHMD        700-500 hPa relative humidity, 200-800 km (%)
  mpi     VMPI        maximum potential intensity (kt)
  pot     VMPI - VMAX potential minus current (best-track) intensity (kt)
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from tc_analogs.paths import PATHS

FILES = {"AL": PATHS.scratch / "ships" / "lsdiaga_1982_2025_sat_ts_7day.txt",
         "EP": PATHS.scratch / "ships" / "lsdiage_1982_2025_sat_ts_7day.txt"}
TEST_YEARS = (2024, 2025)
LEADS = tuple(range(-12, 169, 6))
FIELDS = {"SHDC": 0.1, "DSST": 0.1, "COHC": 1.0, "NOHC": 1.0, "RHMD": 1.0, "VMPI": 1.0, "VMAX": 1.0}
PREDICTORS = ("shear", "sst", "ohc", "rh_mid", "mpi", "pot")
# SHIPS GOES IR predictors from the IR00 record (imagery at t = 0; "not time dependent", 20 values in the 5-character
# columns starting at the t = 0 column). Item 1 is the image time (hhmm relative to the case; kept as a diagnostic),
# items 18-20 are storm-size inputs (not used). IRM1 / IRM3 (1.5 h / 3 h before t), PC00 and IRXX are never read.
IR_ITEMS = {2: ("ir_bt_mean_0_200", 0.1), 3: ("ir_bt_sd_0_200", 0.1), 4: ("ir_bt_mean_100_300", 0.1),
            5: ("ir_bt_sd_100_300", 0.1), 6: ("ir_pct_lt_m10", 1.0), 7: ("ir_pct_lt_m20", 1.0),
            8: ("ir_pct_lt_m30", 1.0), 9: ("ir_pct_lt_m40", 1.0), 10: ("ir_pct_lt_m50", 1.0),
            11: ("ir_pct_lt_m60", 1.0), 12: ("ir_bt_max_0_30", 0.1), 13: ("ir_bt_mean_0_30", 0.1),
            14: ("ir_r_bt_max", 1.0), 15: ("ir_bt_min_20_120", 0.1), 16: ("ir_bt_mean_20_120", 0.1),
            17: ("ir_r_bt_min", 1.0)}
IR_PREDICTORS = tuple(name for name, _ in IR_ITEMS.values())
ID = re.compile(r"\b([A-Z]{2}\d{6})\b")


def _value(line, lead=0):
    """The value at `lead` hours of a predictor line (NaN for 9999). Only lead 0 is allowed."""
    if lead != 0:
        raise ValueError(f"leakage rule: only lead time 0 may be read, not {lead}")
    i = LEADS.index(lead)
    s = line[5 * i:5 * i + 5].strip()
    return np.nan if s in ("", "9999") else float(s)


def _ir00(line, item):
    """Item `item` (1-20) of an IR00 line (the t = 0 GOES image); NaN for 9999."""
    if not 1 <= item <= 20:
        raise ValueError(item)
    s = line[5 * (item + 1):5 * (item + 2)].strip()
    return np.nan if s in ("", "9999") else float(s)


def parse(path, years=range(2017, 2024), lead=0, final_test_run=False, exclude=()):
    """DataFrame (atcf_id, time, SHDC, DSST, COHC, NOHC, RHMD, VMPI, VMAX) in file units scaled to physical ones,
    one row per SHIPS case of `years`, values at t = 0. Fields in `exclude` are never read (left NaN); the
    label-free pre-flight excludes VMAX."""
    if lead != 0:
        raise ValueError(f"leakage rule: only lead time 0 may be read, not {lead}")
    years = set(years)
    if years & set(TEST_YEARS) and not final_test_run:
        raise ValueError("2024-2025 are test years: refused without final_test_run=True")
    rows, cur = [], None
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            label = line[156:160]
            if label == "HEAD":
                m = ID.search(line)
                atcf = m.group(1) if m else ""
                cur = None
                if atcf[-4:].isdigit() and int(atcf[-4:]) in years:
                    tok = line.split()
                    t = pd.Timestamp(f"20{tok[1][:2]}-{tok[1][2:4]}-{tok[1][4:6]} {tok[2]}:00", tz="UTC")
                    cur = {"atcf_id": atcf, "time": t}
            elif label == "LAST":
                if cur is not None:
                    rows.append(cur)
                cur = None
            elif cur is not None and label in FIELDS and label not in exclude:
                cur[label] = _value(line, 0) * FIELDS[label]
            elif cur is not None and label == "IR00":
                cur["ir_time_hhmm"] = _ir00(line, 1)
                for item, (name, scale) in IR_ITEMS.items():
                    cur[name] = _ir00(line, item) * scale
    df = pd.DataFrame(rows, columns=["atcf_id", "time", *FIELDS, "ir_time_hhmm", *IR_PREDICTORS])
    return df.drop_duplicates(["atcf_id", "time"])


def load(years=range(2017, 2024), basins=("AL", "EP"), cache=True):
    """Both basins' cases (cached as parquet-free .pkl next to the raw files). Never the test years."""
    if set(years) & set(TEST_YEARS):
        raise ValueError("2024-2025 are test years: use load_test(final_test_run=True) (final_run test mode only)")
    out = []
    for b in basins:
        pkl = FILES[b].with_suffix(f".t0ir_{min(years)}_{max(years)}.pkl")
        if cache and pkl.exists():
            df = pd.read_pickle(pkl)
        else:
            df = parse(FILES[b], years)
            df = df[df["atcf_id"].str[:2] == b]
            if cache:
                df.to_pickle(pkl)
        out.append(df)
    return pd.concat(out, ignore_index=True)


def load_test(final_test_run=False, basins=("AL", "EP"), files=None):
    """The 2024-2025 cases of both basins, for the single final test run only (never cached). Refused unless
    final_test_run is True."""
    if final_test_run is not True:
        raise ValueError("2024-2025 are test years: load_test needs final_test_run=True (final_run test mode)")
    files = files or FILES
    out = []
    for b in basins:
        df = parse(files[b], TEST_YEARS, final_test_run=True)
        out.append(df[df["atcf_id"].str[:2] == b])
    return pd.concat(out, ignore_index=True)


def predictors(df, ohc="COHC"):
    """The predictor table (physical units) from parsed cases; ohc 'COHC' (main) or 'NOHC' (sensitivity)."""
    return pd.DataFrame({"atcf_id": df["atcf_id"], "time": df["time"], "shear": df["SHDC"], "sst": df["DSST"],
                         "ohc": df[ohc], "rh_mid": df["RHMD"], "mpi": df["VMPI"],
                         "pot": df["VMPI"] - df["VMAX"]})


def ir_predictors(df):
    """The SHIPS IR predictor table (IR00 items 2-17) from parsed cases."""
    return df[["atcf_id", "time", *IR_PREDICTORS]].copy()


def match(storms, times, table, interpolate=False, columns=PREDICTORS):
    """[n, len(PREDICTORS)] predictors for each (storm, anchor time); NaN where there is no SHIPS case at exactly
    that synoptic time or a value is missing. No interpolation."""
    if interpolate:
        raise NotImplementedError("interpolation is off: only exact synoptic SHIPS cases are used")
    t = pd.to_datetime(pd.Series(np.asarray(times, dtype=str)), utc=True)
    key = pd.DataFrame({"atcf_id": np.asarray(storms, dtype=str), "time": t})
    m = key.merge(table, on=["atcf_id", "time"], how="left")
    if len(m) != len(key):
        raise ValueError("duplicate SHIPS cases for a (storm, time)")
    return m[list(columns)].to_numpy(float)
