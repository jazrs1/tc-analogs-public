#!/usr/bin/env python
"""List every 2017-2025 HURDAT2 storm that reached hurricane strength but is not in configs/analog_splits.json,
with the step that dropped it. Writes docs/results/missing_storms.csv; prints a summary.

    .venv\\Scripts\\python.exe scripts\\audit_missing_storms.py

Reads only HURDAT2 header lines for storms excluded by design (the exclusion list, hurdat2.sealed_ids(), and
the spent 2025 test storms): their records are never parsed, so whether they reached hurricane
strength is not checked here and they are listed by ID with the design reason. Every other AL/EP/CP ID of
2017-2025 is parsed for status HU records (hurricane strength = any HU record, >= 64 kt).

For train and validation storms only, it also lists in-split hurricanes that keep no filtered window, counts the
windows lost to the GOES-17 DQF exclusions, and counts windows whose status at t+24 h is not TS/HU (the code
filters status at t only). Window counts mirror StormWindowDataset (checked: equal for 253 of 255 train/val storms,
within one window for the other 2, which have off-synoptic frames inside the +-5 min tolerance; 568 eval windows
exactly). Test storms: only their IDs are read (no window, image or label). Writes missing_storms.json too.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from hurricane_intensity import config, hurdat2
from hurricane_intensity.dataset import SPENT_2025, STORM_ID

from tc_analogs.paths import CONFIGS, PATHS, REPO_ROOT

YEARS = range(2017, 2026)
OUT = REPO_ROOT / "docs" / "results" / "missing_storms.csv"


def headers(path):
    """(atcf_id, name, n_records) for each storm header in a HURDAT2 file."""
    lines = Path(path).read_text().splitlines()
    i = 0
    while i < len(lines):
        parts = [p.strip() for p in lines[i].split(",")]
        n = int(parts[2])
        yield parts[0].upper(), parts[1], n
        i += n + 1


def goes17_excluded():
    """{storm: set of crop paths} for the GOES-17 frames in configs/analog_excluded_crops.txt (the NaN-frame
    entries there have no _G17_ source and are left out)."""
    listed = {ln.strip() for ln in (CONFIGS / "analog_excluded_crops.txt").read_text().splitlines() if ln.strip()}
    out = {}
    for p in listed:
        storm = p.replace("/", "\\").split("\\")[0]
        out.setdefault(storm, set()).add(p)
    g17 = {}
    for storm, paths in out.items():
        m = pd.read_csv(PATHS.processed / storm / "manifest.csv")
        keep = set(m.loc[m["crop_path"].isin(paths) & m["source_key"].astype(str).str.contains("_G17_"),
                         "crop_path"])
        if keep:
            g17[storm] = keep
    return g17


def windows(atcf, g17_paths=()):
    """Filtered windows of one storm, as StormWindowDataset builds them (history 2, T 9, 3 h steps: frames
    t-6 h .. t+24 h must all exist; centre over water at t and t+24 h; status TS or HU at t only, as the code
    does). Returns (kept, kept had the GOES-17 frames been included, reason when none is kept), where each kept
    list holds (t, status at t+24 h, eval-eligible)."""
    from global_land_mask import globe

    m = pd.read_csv(PATHS.processed / atcf / "manifest.csv")
    m = m.assign(t=pd.to_datetime(m["sample_time"], utc=True)).sort_values("t")
    st = m["status"].where(m["status"].notna() & (m["status"].astype(str).str.strip() != "")).ffill()
    m = m.assign(status=st)
    built = pd.read_csv(PATHS.storm_windows / f"{atcf}.csv")
    built["t"] = pd.to_datetime(built["time"], utc=True)
    fix = set(built.loc[built["is_fix"] == 1, "t"])
    have_built = set(built["t"])
    have_all = have_built | set(m.loc[m["crop_path"].isin(g17_paths), "t"])
    info = m.set_index("t")
    steps = [pd.Timedelta(hours=h) for h in range(-6, 25, 3)]
    out, reasons = [], set()
    for have in (have_built, have_all):
        kept = []
        for t in sorted(have):
            if not all(t + d in have for d in steps):
                continue
            t24 = t + pd.Timedelta(hours=24)
            a, b = info.loc[t], info.loc[t24]
            if a["status"] not in ("TS", "HU"):
                reasons.add("status not TS/HU at t")
            elif globe.is_land(a["lat"], a["lon"]) or globe.is_land(b["lat"], b["lon"]):
                reasons.add("centre over land at t or t+24 h")
            else:
                kept.append((t, b["status"], t.hour % 6 == 0 and t in fix and t24 in fix))
        out.append(kept)
        if have is have_built and not kept and not reasons:
            reasons.add("no 33 h gap-free run of 3-hourly frames")
    why = "; ".join(sorted(reasons))
    if not out[0] and out[1]:
        why = (f"GOES-17 DQF exclusions remove every window that would pass the filters ({len(g17_paths)} frames excluded; "
               f"{len(out[1])} filtered windows without them)")
    return out[0], out[1], why


def post_t_loss(storms):
    """(windows as built, windows if only the input frames t-6 h, t-3 h, t were required) over `storms`: the label
    at t+24 h comes from best track, so frames after t are not needed by the model. Same filters as built."""
    from global_land_mask import globe

    built = relaxed = 0
    full = [pd.Timedelta(hours=h) for h in range(-6, 25, 3)]
    inp = [pd.Timedelta(hours=h) for h in (-6, -3, 0)]
    d24 = pd.Timedelta(hours=24)
    for s in storms:
        m = pd.read_csv(PATHS.processed / s / "manifest.csv")
        m = m.assign(t=pd.to_datetime(m["sample_time"], utc=True)).sort_values("t")
        m = m.assign(status=m["status"].where(m["status"].notna() & (m["status"].astype(str).str.strip() != "")).ffill())
        info = m.drop_duplicates("t").set_index("t")
        have = set(pd.to_datetime(pd.read_csv(PATHS.storm_windows / f"{s}.csv")["time"], utc=True))
        for t in sorted(have):
            if t + d24 not in info.index:
                continue
            a, b = info.loc[t], info.loc[t + d24]
            if a["status"] not in ("TS", "HU") or globe.is_land(a["lat"], a["lon"]) or globe.is_land(b["lat"], b["lon"]):
                continue
            if all(t + x in have for x in inp):
                relaxed += 1
                built += all(t + x in have for x in full)
    return built, relaxed


def main():
    sealed = hurdat2.sealed_ids()
    splits = json.loads((CONFIGS / "analog_splits.json").read_text())
    in_split = {s: k for k in ("train", "val", "test") for s in splits[k]}
    storms = pd.read_csv(CONFIGS / "analog_storms.csv").set_index("atcf_id")
    ep_path = hurdat2.verify_pinned_hurdat2(config.HURDAT2_EP_CACHE_PATH)
    rows = []
    for basin_file, path in (("atlantic", config.HURDAT2_CACHE_PATH), ("nepac", ep_path)):
        for atcf, name, _ in headers(path):
            if not atcf[-4:].isdigit() or int(atcf[-4:]) not in YEARS or atcf in in_split:
                continue
            row = {"atcf_id": atcf, "name": name, "year": int(atcf[-4:]), "file": basin_file}
            if atcf in sealed:
                rows.append({**row, "peak_hu_kt": "", "step": "storm list",
                             "reason": "excluded by design (held out for separate work); records not read"})
                continue
            if atcf in SPENT_2025:
                rows.append({**row, "peak_hu_kt": "", "step": "storm list",
                             "reason": "spent 2025 test storm (SPENT_2025); records not read"})
                continue
            if not STORM_ID.fullmatch(atcf):
                rows.append({**row, "peak_hu_kt": "", "step": "storm list", "reason": "malformed ID"})
                continue
            try:
                _, hu = hurdat2.parse_storm(atcf, path, include_statuses=("HU",))
            except KeyError:
                continue  # never a hurricane
            if hu.empty:
                continue
            peak = int(hu["wind_kt"].max())
            if atcf[:2] not in ("AL", "EP"):
                step, reason = "storm list", f"{atcf[:2]} basin ID (only AL and EP IDs are listed)"
            elif atcf not in storms.index:
                step, reason = "storm list", "not in analog_storms.csv (unexpected: has HU records)"
            elif int(storms.loc[atcf, "usable"]) == 0:
                r = storms.loc[atcf]
                step = "coverage probe"
                reason = (f"{r['reason']} ({r['bucket']}, median VZA {r['median_vza']} deg, "
                          f"{100 * r['frac_vza_ok']:.0f}% of fixes <= 70 deg)")
            else:
                step, reason = "crops/windows", "usable but no storm_windows files"
            rows.append({**row, "peak_hu_kt": peak, "step": step, "reason": reason})
    # In-split hurricanes that keep no filtered window (train/val only: test storms' window files are not read).
    # Also counts the train/val windows lost to the GOES-17 DQF exclusions (configs/analog_excluded_crops.txt).
    dqf = goes17_excluded()
    lost = {"storms": 0, "windows_with": 0, "windows_without": 0}
    t24 = {s: {"windows": 0, "not_ts_hu_t24": 0, "eval": 0, "eval_not_ts_hu_t24": 0} for s in ("train", "val")}
    for split in ("train", "val"):
        for atcf in splits[split]:
            path = config.HURDAT2_CACHE_PATH if atcf.startswith("AL") else ep_path
            kept, kept_all, why = windows(atcf, dqf.get(atcf, set()))
            c = t24[split]
            c["windows"] += len(kept)
            c["not_ts_hu_t24"] += sum(s not in ("TS", "HU") for _, s, _ in kept)
            c["eval"] += sum(e for _, _, e in kept)
            c["eval_not_ts_hu_t24"] += sum(e and s not in ("TS", "HU") for _, s, e in kept)
            if dqf.get(atcf):
                lost["storms"] += 1
                lost["windows_with"] += len(kept)
                lost["windows_without"] += len(kept_all)
            if kept:
                continue
            try:
                name, hu = hurdat2.parse_storm(atcf, path, include_statuses=("HU",))
            except KeyError:
                continue
            if hu.empty:
                continue
            rows.append({"atcf_id": atcf, "name": name, "year": int(atcf[-4:]), "file": split,
                         "peak_hu_kt": int(hu["wind_kt"].max()), "step": "windows (in split, none kept)",
                         "reason": why})
    rows.sort(key=lambda r: (r["year"], r["atcf_id"]))
    print(f"GOES-17 DQF exclusions, train/val: {lost['storms']} storms keep {lost['windows_with']} filtered "
          f"windows; without the exclusions they would have {lost['windows_without']}")
    print(f"status at t+24 h (not filtered by the code, which checks status at t only): {t24}")
    pb, pr = post_t_loss(splits["train"])
    post = {"train_built": pb, "train_input_frames_only": pr, "lost": pr - pb, "lost_share": (pr - pb) / pr}
    print(f"post-t frame requirement, train: {post}")
    json.dump({"goes17_dqf": lost, "status_t24": t24, "post_t_requirement": post},
              open(OUT.with_suffix(".json"), "w"), indent=1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['atcf_id']} {r['name']:<10} peak {r['peak_hu_kt'] or '?':>4}  [{r['step']}] {r['reason']}")
    print(f"processed dirs for sealed IDs present: "
          f"{sum((PATHS.processed / s).exists() for s in sealed)} (expected 0)")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
