"""The label-free test pre-flight (final_run --preflight) never reads a label: synthetic storm, SHIPS and a-deck."""
import json

import numpy as np
import pandas as pd
import pytest

from tc_analogs import environment as E
from tc_analogs import final_preflight as FPF
from tc_analogs import final_run

from test_environment import record

STORM = "AL012024"


def make_storm(d, n=30):
    t = pd.date_range("2024-06-01 00:00", periods=n, freq="3h", tz="UTC")
    pd.DataFrame({"time": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "intensity_kt": [999.0] * n, "is_fix": [1, 0] * (n // 2),
                  "lat": 20.0, "lon": -60.0, "status": ["TS"] * n}).to_csv(d / f"{STORM}.csv", index=False)
    np.save(d / f"{STORM}.npy", np.zeros((n, 1, 4, 4), np.float32))


@pytest.fixture
def setup(tmp_path, monkeypatch):
    make_storm(tmp_path)
    ships = tmp_path / "ships.txt"
    ships.write_text(record(atcf=STORM, date="240601", hour="06", t0={"VMAX": 77, "SHDC": 100, "DSST": 290,
                                                                       "COHC": 50, "NOHC": 40, "RHMD": 60, "VMPI": 150}))
    (tmp_path / "aal012024.dat.gz").write_bytes(b"x")
    calls = []
    real = pd.read_csv

    def spy(path, *a, **k):
        calls.append((str(path), k.get("usecols")))
        return real(path, *a, **k)

    monkeypatch.setattr(pd, "read_csv", spy)
    import hurricane_intensity.hurdat2 as V

    for fn in ("parse_storm", "read_positions"):
        monkeypatch.setattr(V, fn, lambda *a, **k: (_ for _ in ()).throw(AssertionError("HURDAT2 read")))
    lines = []
    real_value = E._value

    def value_spy(line, lead=0):
        lines.append(line[156:160])
        return real_value(line, lead)

    monkeypatch.setattr(E, "_value", value_spy)
    return tmp_path, ships, calls, lines


def test_preflight_reads_no_label(setup):
    d, ships, calls, lines = setup
    res = FPF.run(storms=[STORM], data_dir=d, ships_files={"AL": ships}, adeck_cache=d, fetch=False,
                  land=lambda la, lo: np.zeros(len(la), bool), out=d / "out")
    # storm CSV: read with usecols, never the label column
    assert calls and all(u is not None and not set(u) & set(FPF.LABEL_COLS) for _, u in calls)
    # SHIPS: VMAX (lead-0 current intensity = nowcast label) is never read; only lead 0 at all
    assert "VMAX" not in lines and {"SHDC", "DSST", "COHC", "RHMD", "VMPI"} <= set(lines)
    t = res["totals"]
    assert t["kept"] == 30 - 2 - 8 and t["candidate"] == t["kept"] and t["adecks_present"] == 1
    assert t["ships_complete_synoptic"] == 0  # the synthetic SHIPS case has no IR00 record
    out = json.loads((d / "out" / "preflight.json").read_text())
    assert "999" not in json.dumps(out)  # the sentinel intensity appears nowhere in the output


def test_ships_exclude_leaves_vmax_nan(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text(record())
    df = E.parse(p, years=[2020], exclude=("VMAX",))
    assert np.isnan(df["VMAX"]).all() and df["SHDC"].iloc[0] == pytest.approx(12.3)


def test_preflight_flag_exclusive_with_final_run():
    with pytest.raises(SystemExit):
        final_run.main(["--preflight", "--final-test-run"])
