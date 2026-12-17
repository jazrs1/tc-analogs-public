"""Data locations, read once from configs/paths.yaml (relative entries resolve against the repo root).

    from tc_analogs.paths import PATHS
    PATHS.storm_windows, PATHS.processed, PATHS.exports, ...

Set TC_ANALOGS_PATHS to use another YAML file (the tests do not need real data and never read it).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = REPO_ROOT / "configs"


@dataclass(frozen=True)
class Paths:
    hurricane_intensity_root: Path
    storm_windows: Path
    processed: Path
    excluded_crops_frozen: Path
    ensemble_members: tuple
    ensemble_sha256: Path
    exports: Path
    scratch: Path

    @property
    def analog_excluded(self):
        return CONFIGS / "analog_excluded_crops.txt"


def _resolve(p):
    p = Path(p)
    return p if p.is_absolute() else (REPO_ROOT / p)


def load(path=None):
    path = Path(path or os.environ.get("TC_ANALOGS_PATHS", CONFIGS / "paths.yaml"))
    raw = yaml.safe_load(path.read_text())
    fields = Paths.__dataclass_fields__
    missing = sorted(set(fields) - set(raw))
    if missing:
        raise KeyError(f"{path} is missing {missing}")
    vals = {k: (tuple(_resolve(p) for p in raw[k]) if k == "ensemble_members" else _resolve(raw[k])) for k in fields}
    return Paths(**vals)


PATHS = load()
