"""Label-free pre-flight of the sealed test run (python -m tc_analogs.final_run --preflight).

For the 2024-2025 test storms it checks that every INPUT the test run needs is present, and reads no label:
  1. frame windows (t-6, t-3, t; the t+24 h frame's existence), built from the storm CSVs' time / is_fix / lat / lon /
     status columns only. `intensity_kt` is never read (pandas usecols), HURDAT2 is never opened, no ΔI24 or I_t is
     formed, and no metric is computed;
  2. the lead-0 SHIPS predictors at each synoptic anchor, from the developmental file's t = 0 column (the leakage rule
     of tc_analogs.environment), EXCLUDING VMAX: lead-0 VMAX is the current intensity, i.e. the nowcast label, so the
     derived predictor `pot` (VMPI - VMAX) is reported as not checked;
  3. the test a-decks: downloaded to the cache if missing; presence and size only (not parsed).
Counts and per-storm missing data go to <exports>/final_test_preflight/{preflight.json, preflight.md}; nothing is
written to final_test/.

Filters reproduced from storm_windows.StormWindowDataset (history 2, T 9, 3 h steps, 5 min tolerance): land at t and
at t + 24 h (positions only), TS/HU status at t. "eval-eligible" = best-track fix rows at t and t + 24 h (the is_fix
flag, not an intensity).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tc_analogs import environment as E
from tc_analogs import ofcl
from tc_analogs.paths import CONFIGS, PATHS
from tc_analogs.storm_windows import TOLERANCE_S, TROPICAL

CSV_COLS = ("time", "is_fix", "lat", "lon", "status")  # never intensity_kt
LABEL_COLS = ("intensity_kt", "wind", "pres", "vmax", "dI", "dI24", "I", "label")
HISTORY, T, STEP_H = 2, 9, 3.0
K24 = 8  # t + 24 h in 3 h steps after the anchor
SHIPS_CHECK = ("SHDC", "DSST", "COHC", "RHMD", "VMPI")  # VMAX deliberately not read
OUT = PATHS.exports / "final_test_preflight"


def test_storms():
    from hurricane_intensity.dataset import SPENT_2025

    s = json.loads((CONFIGS / "analog_splits.json").read_text())["test"]
    bad = [x for x in s if x in SPENT_2025]
    if bad:
        raise SystemExit(f"spent test storms in the test list: {bad}")
    return s


def read_inputs_csv(path):
    """The window-building columns of a storm CSV; the label column is never read."""
    df = pd.read_csv(path, usecols=list(CSV_COLS))
    assert not set(df.columns) & set(LABEL_COLS)
    return df


def windows_for_storm(storm, data_dir, land=None):
    """(rows per window, per-window flags dict) for one storm, from inputs only."""
    df = read_inputs_csv(Path(data_dir) / f"{storm}.csv")
    times = pd.to_datetime(df["time"], utc=True)
    secs = ((times - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()).to_numpy()
    frames = np.load(Path(data_dir) / f"{storm}.npy", mmap_mode="r")
    if frames.shape[0] != len(df):
        raise ValueError(f"{storm}: {frames.shape[0]} frames vs {len(df)} CSV rows")
    lat, lon = df["lat"].to_numpy(float), df["lon"].to_numpy(float)
    on_land = land(lat, lon) if land is not None else np.zeros(len(df), bool)
    tropical = df["status"].astype(str).str.strip().isin(TROPICAL).to_numpy()
    synoptic = ((times.dt.hour % 6 == 0) & (times.dt.minute == 0)).to_numpy()
    fix = df["is_fix"].to_numpy().astype(bool) & synoptic
    offsets = np.arange(-HISTORY, T) * STEP_H * 3600
    out = {"candidate": 0, "land": 0, "status": 0, "kept": 0, "eval_eligible": 0, "nonfinite_input_frames": 0,
           "synoptic_anchors_kept": 0}
    kept = []
    for start in range(len(secs)):
        targets = secs[start] + offsets
        if targets[-1] > secs[-1] + TOLERANCE_S or targets[0] < secs[0] - TOLERANCE_S:
            continue
        hi = np.minimum(np.searchsorted(secs, targets), len(secs) - 1)
        lo = np.maximum(hi - 1, 0)
        rows = np.where(np.abs(secs[lo] - targets) <= np.abs(secs[hi] - targets), lo, hi)
        if not (np.abs(secs[rows] - targets) <= TOLERANCE_S).all():
            continue
        out["candidate"] += 1
        a = HISTORY
        if on_land[rows[a]] or on_land[rows[a + K24]]:
            out["land"] += 1
            continue
        if not tropical[rows[a]]:
            out["status"] += 1
            continue
        out["kept"] += 1
        out["eval_eligible"] += bool(fix[rows[a]] and fix[rows[a + K24]])
        out["synoptic_anchors_kept"] += bool(synoptic[rows[a]])
        if not np.isfinite(np.asarray(frames[rows[:a + 1]])).all():
            out["nonfinite_input_frames"] += 1
        kept.append((storm, str(df["time"].iloc[rows[a]]), bool(synoptic[rows[a]])))
    return kept, out


def ships_lead0(files=None):
    """Lead-0 SHIPS predictors for the test years, VMAX excluded (see module docstring)."""
    files = files or E.FILES
    out = []
    for b, path in files.items():
        df = E.parse(path, E.TEST_YEARS, final_test_run=True, exclude=("VMAX",))
        out.append(df[df["atcf_id"].str[:2] == b])
    return pd.concat(out, ignore_index=True)


def run(storms=None, data_dir=None, ships_files=None, adeck_cache=None, fetch=True, land=None, out=OUT):
    storms = storms or test_storms()
    data_dir = Path(data_dir or PATHS.storm_windows)
    if land is None:
        from global_land_mask import globe

        land = lambda la, lo: np.asarray(globe.is_land(la, lo), bool)  # noqa: E731
    per, allw = {}, []
    for s in storms:
        kept, c = windows_for_storm(s, data_dir, land)
        per[s] = c
        allw += kept
    sh = ships_lead0(ships_files)
    key = {(r.atcf_id, r.time) for r in sh.itertuples() if all(np.isfinite(getattr(r, f)) for f in SHIPS_CHECK)
           and np.isfinite(r.ir_bt_mean_0_200)}
    for s in storms:
        per[s]["ships_complete_synoptic"] = 0
    for s, t, syn in allw:
        if syn and (s, pd.Timestamp(t)) in key:
            per[s]["ships_complete_synoptic"] += 1
    cache = Path(adeck_cache or ofcl.CACHE)
    for s in storms:
        p = cache / ofcl.adeck_url(s).rsplit("/", 1)[1]
        if fetch and not p.is_file():
            try:
                ofcl.fetch(s, cache)
            except Exception as e:  # noqa: BLE001
                per[s]["adeck_error"] = str(e)[:120]
        per[s]["adeck_bytes"] = p.stat().st_size if p.is_file() else 0
    tot = {k: int(sum(v[k] for v in per.values())) for k in ("candidate", "land", "status", "kept", "eval_eligible",
                                                             "synoptic_anchors_kept", "nonfinite_input_frames",
                                                             "ships_complete_synoptic")}
    tot["storms"] = len(storms)
    tot["storms_with_kept_windows"] = sum(v["kept"] > 0 for v in per.values())
    tot["adecks_present"] = sum(v["adeck_bytes"] > 0 for v in per.values())
    res = {"totals": tot, "per_storm": per, "ships_checked": list(SHIPS_CHECK) + ["IR00"],
           "not_read": ["intensity_kt", "HURDAT2", "SHIPS VMAX (so pot is not checked)", "a-deck contents"]}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "preflight.json").write_text(json.dumps(res, indent=1))
    md = ["| Storm | Candidate windows | Land | Not TS/HU at t | Kept | Eval-eligible (fix) | Synoptic kept | "
          "SHIPS complete (synoptic) | Non-finite input frames | a-deck |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s, v in per.items():
        md.append(f"| {s} | {v['candidate']} | {v['land']} | {v['status']} | {v['kept']} | {v['eval_eligible']} | "
                  f"{v['synoptic_anchors_kept']} | {v['ships_complete_synoptic']} | {v['nonfinite_input_frames']} | "
                  f"{'ok' if v['adeck_bytes'] else 'MISSING'} |")
    (out / "preflight.md").write_text("Totals: " + json.dumps(tot) + "\n\n" + "\n".join(md) + "\n", encoding="utf-8")
    return res
