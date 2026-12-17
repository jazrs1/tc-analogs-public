"""NHC official forecasts (OFCL) from the ATCF a-decks, matched to analog windows by storm and time.

Source: https://ftp.nhc.noaa.gov/atcf/archive/<year>/a<basin><nn><year>.dat.gz (basin 'al' or 'ep', lower case).
Files are cached under <scratch>/adeck/ (gitignored) and only ever downloaded for the storms asked for.

A-deck lines are comma-separated: BASIN, CY, YYYYMMDDHH, TECHNUM, TECH, TAU, LAT, LON, VMAX, MSLP, TY, RAD, ...
One forecast time can repeat a TAU on several lines (one per wind-radius threshold) with the same VMAX; the first
line per (time, TECH, TAU) is kept.

Conventions:
- OFCL is keyed to the synoptic time t, although NHC issues the advisory about 3 h later, with observations up
  to then.
- OFCL's tau-0 VMAX is its real-time initial intensity, not the final best track.
- OFCL's ΔI24 forecast is VMAX(tau 24) - VMAX(tau 0). Its 24 h intensity forecast is VMAX(tau 24).
"""
from __future__ import annotations

import gzip
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from tc_analogs.paths import PATHS

URL = "https://ftp.nhc.noaa.gov/atcf/archive/{year}/a{basin}{num}{year}.dat.gz"
CACHE = PATHS.scratch / "adeck"


def adeck_url(storm):
    """'AL132023' -> https://ftp.nhc.noaa.gov/atcf/archive/2023/aal132023.dat.gz"""
    return URL.format(year=storm[4:8], basin=storm[:2].lower(), num=storm[2:4])


def fetch(storm, cache=None):
    """Path of the cached a-deck for `storm`, downloading it once (raises on HTTP errors)."""
    cache = Path(cache or CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / adeck_url(storm).rsplit("/", 1)[1]
    if not path.exists() or path.stat().st_size == 0:
        tmp = path.with_suffix(".part")
        req = urllib.request.Request(adeck_url(storm), headers={"User-Agent": "tc-analogs research script"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            f.write(r.read())
        tmp.replace(path)
    return path


def parse(lines, tech="OFCL", taus=(0, 24)):
    """DataFrame (time UTC, tau, vmax) for `tech` at `taus` from a-deck text lines; first line per (time, tau)."""
    rows = []
    for ln in lines:
        f = [x.strip() for x in ln.split(",")]
        if len(f) < 9 or f[4] != tech:
            continue
        try:
            tau, vmax = int(f[5]), float(f[8])
        except ValueError:
            continue
        if tau in taus and vmax > 0:
            rows.append((pd.to_datetime(f[2], format="%Y%m%d%H", utc=True), tau, vmax))
    df = pd.DataFrame(rows, columns=["time", "tau", "vmax"])
    return df.drop_duplicates(["time", "tau"], keep="first").reset_index(drop=True)


def load(storm, cache=None):
    with gzip.open(fetch(storm, cache), "rt", errors="replace") as f:
        return parse(f.readlines())


def match(storms, times, cache=None):
    """OFCL tau-0 and tau-24 VMAX for each (storm, time) window; NaN where OFCL has no such forecast."""
    storms = np.asarray(storms)
    t = pd.DatetimeIndex(pd.to_datetime(pd.Series(np.asarray(times)), utc=True))
    v0, v24 = np.full(len(storms), np.nan), np.full(len(storms), np.nan)
    for s in np.unique(storms):
        df = load(s, cache)
        m = np.flatnonzero(storms == s)
        for tau, out in ((0, v0), (24, v24)):
            d = df[df["tau"] == tau].set_index("time")["vmax"]
            out[m] = d.reindex(t[m]).to_numpy(float)
    return v0, v24
