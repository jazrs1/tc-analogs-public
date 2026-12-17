import numpy as np
import pandas as pd
import pytest

from tc_analogs import environment as E


def line(values, label):
    """A SHIPS predictor line: 31 five-character columns (-12 ... +168 h), then the label at column 157."""
    body = "".join(f"{v:>5}" for v in values)
    return body.ljust(156) + label.ljust(4) + " " * 20 + "\n"


def record(atcf="AL092020", date="200910", hour="06", t0=None, other=7777):
    """One case; every non-zero lead holds the sentinel `other`, t = 0 holds t0[field]."""
    t0 = t0 or {"VMAX": 50, "SHDC": 123, "DSST": 287, "COHC": 60, "NOHC": 55, "RHMD": 64, "VMPI": 140}
    head = f" XXXX {date} {hour}   50   20.0   50.0 1000 {atcf}".ljust(156) + "HEAD".ljust(24) + "\n"
    out = [head, line(list(range(-12, 169, 6)), "TIME")]
    for k, v in t0.items():
        vals = [other] * 31
        vals[2] = v
        out.append(line(vals, k))
    out.append(" " * 156 + "LAST".ljust(24) + "\n")
    return "".join(out)


def test_reads_only_lead_zero(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text(record() + record(hour="12", t0={"VMAX": 55, "SHDC": 9999, "DSST": 290, "COHC": 61, "NOHC": 9999,
                                                     "RHMD": 70, "VMPI": 141}))
    df = E.parse(p, years=[2020])
    assert len(df) == 2
    vals = df[list(E.FIELDS)].to_numpy(float)
    assert not np.isin(vals, [7777, 777.7]).any()  # no value from a non-zero lead column
    r = df.iloc[0]
    assert r["SHDC"] == pytest.approx(12.3) and r["DSST"] == pytest.approx(28.7) and r["VMAX"] == 50
    assert np.isnan(df.iloc[1]["SHDC"]) and np.isnan(df.iloc[1]["NOHC"])  # 9999 -> NaN, not imputed
    assert df.iloc[0]["time"] == pd.Timestamp("2020-09-10 06:00", tz="UTC")


def test_nonzero_lead_refused(tmp_path):
    with pytest.raises(ValueError, match="leakage"):
        E._value(line([1] * 31, "SHDC"), lead=6)
    with pytest.raises(ValueError, match="leakage"):
        E._value(line([1] * 31, "SHDC"), lead=-6)
    p = tmp_path / "s.txt"
    p.write_text(record())
    with pytest.raises(ValueError, match="leakage"):
        E.parse(p, years=[2020], lead=24)


def test_value_reader_never_called_with_nonzero_lead(tmp_path, monkeypatch):
    seen = []
    orig = E._value

    def spy(ln, lead=0):
        seen.append(lead)
        return orig(ln, lead)
    monkeypatch.setattr(E, "_value", spy)
    p = tmp_path / "s.txt"
    p.write_text(record())
    E.parse(p, years=[2020])
    assert seen and set(seen) == {0}


def test_test_years_refused(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text(record(atcf="AL012024", date="240701"))
    with pytest.raises(ValueError, match="test years"):
        E.parse(p, years=[2024])
    assert len(E.parse(p, years=[2020])) == 0  # a 2024 case is skipped, never parsed


def test_match_exact_synoptic_and_pot(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text(record())
    tab = E.predictors(E.parse(p, years=[2020]))
    X = E.match(["AL092020", "AL092020", "AL102020"],
                ["2020-09-10T06:00:00Z", "2020-09-10T09:00:00Z", "2020-09-10T06:00:00Z"], tab)
    assert X.shape == (3, len(E.PREDICTORS))
    assert X[0, E.PREDICTORS.index("pot")] == 140 - 50
    assert np.isnan(X[1]).all() and np.isnan(X[2]).all()  # off-synoptic / other storm: no interpolation
    with pytest.raises(NotImplementedError):
        E.match(["AL092020"], ["2020-09-10T06:00:00Z"], tab, interpolate=True)


def ir_line(values, label):
    body = " " * 10 + "".join(f"{v:>5}" for v in values) + "".join(f"{9999:>5}" for _ in range(29 - len(values)))
    return body.ljust(156) + label.ljust(4) + " " * 20 + "\n"


def test_ir00_read_and_past_or_pc_records_ignored(tmp_path):
    rec = record()
    ir = ir_line([0, -412, 175, -381, 227, 93, 86, 71, 54, 38, 26, -347, -407, 30, -465, -383, 118, 95, 158, 124], "IR00")
    past = ir_line([-130] + [7777] * 19, "IRM3") + ir_line([-90] + [7777] * 19, "IRM1") + ir_line([7777] * 10, "PC00")
    rec = rec.replace(" " * 156 + "LAST", ir + past + " " * 156 + "LAST")
    p = tmp_path / "s.txt"
    p.write_text(rec)
    df = E.parse(p, years=[2020])
    r = df.iloc[0]
    assert r["ir_bt_mean_0_200"] == pytest.approx(-41.2) and r["ir_pct_lt_m10"] == 93
    assert r["ir_r_bt_min"] == 118 and r["ir_time_hhmm"] == 0
    vals = df[list(E.IR_PREDICTORS)].to_numpy(float)
    assert not np.isin(vals, [7777, 777.7]).any()  # IRM1 / IRM3 / PC00 never read
    X = E.match(["AL092020"], ["2020-09-10T06:00:00Z"], E.ir_predictors(df), columns=E.IR_PREDICTORS)
    assert X.shape == (1, 16) and np.isfinite(X).all()
