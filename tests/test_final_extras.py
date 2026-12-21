"""Synthetic-data tests for the test-plan additions (tc_analogs.final_extras, final_run preflight, the gated SHIPS
test-year reader). No real data is read."""
import hashlib

import numpy as np
import pandas as pd
import pytest

from tc_analogs import environment as E
from tc_analogs import final_extras as X
from tc_analogs import final_run
from tc_analogs import v2b_metrics as M
from tc_analogs.v2b_report import arm_table

from test_environment import record


# ---- rule comparisons -------------------------------------------------------------------------------------------

def _synthetic(n_storms=12, per=6, seed=0):
    rng = np.random.default_rng(seed)
    storms = np.repeat([f"AL{i:02d}2020" for i in range(n_storms)], per)
    dI = rng.normal(0, 15, len(storms))
    I = rng.uniform(35, 140, len(storms))
    return storms, dI, I, rng


def test_paired_diff_equals_arm_table_ci():
    storms, dI, I, rng = _synthetic()
    a = [{"dI24": dI + rng.normal(0, 5, len(dI)), "p_ri": rng.uniform(0, 1, len(dI)), "I_t": I} for _ in range(3)]
    b = [{"dI24": dI + rng.normal(0, 9, len(dI)), "p_ri": rng.uniform(0, 1, len(dI)), "I_t": I} for _ in range(3)]
    t = arm_table({"pdal": a, "mse": b}, storms, dI, I, 0.1, diffs=("mse",))
    lo, hi, _ = t["diff_ci"]["pdal-mse"]["dI_mae"]
    # with the default 1,000 resamples, seed 0, arm_table's CI must be reproduced exactly
    d = X.paired_diff(a, b, "dI24", dI, storms)
    assert d["ci"] == pytest.approx([lo, hi], abs=1e-12)
    assert d["point"] == pytest.approx(t["point"]["pdal"]["dI_mae"][0] - t["point"]["mse"]["dI_mae"][0], abs=1e-12)


def test_paired_diff_seed_mean_inside_resample():
    storms, dI, I, rng = _synthetic(n_storms=5, per=3)
    a = [{"I_t": I + rng.normal(0, 3, len(I))} for _ in range(3)]
    b = [{"I_t": I + rng.normal(0, 6, len(I))}]
    d = X.paired_diff(a, b, "I_t", I, storms, n=50, seed=0)
    boots = M.storm_bootstrap(storms, n=50, seed=0)
    by_hand = [np.mean([np.abs(r["I_t"][ix] - I[ix]).mean() for r in a]) - np.abs(b[0]["I_t"][ix] - I[ix]).mean()
               for ix in boots]
    assert d["ci"] == pytest.approx(list(M.ci(by_hand)[:2]), abs=1e-12)
    assert d["resamples"] == 50 and d["n_storms"] == 5


def test_decisions_verdicts():
    storms, dI, I, rng = _synthetic()
    good = [{"dI24": dI + rng.normal(0, 1, len(dI)), "I_t": I + rng.normal(0, 1, len(I))} for _ in range(3)]
    bad = [{"dI24": dI + rng.normal(0, 20, len(dI)), "I_t": I + rng.normal(0, 20, len(I))} for _ in range(3)]
    arms = {"mse_knn": good, "mse": bad, "pdal": bad, "arm_e": good}
    d = X.decisions(arms, {"dI": dI, "I": I}, storms)
    assert set(d) == {"primary", "secondary"}
    assert d["primary"]["passed"] and d["primary"]["ci"][1] < 0
    assert not d["secondary"]["passed"] and d["secondary"]["ci"][0] > 0
    assert d["primary"]["metric"] == "dI_mae" and d["secondary"]["metric"] == "now_mae"


def test_decisions_ci_touching_zero_fails():
    storms, dI, I, rng = _synthetic()
    same = [{"dI24": dI + rng.normal(0, 5, len(dI)), "I_t": I} for _ in range(3)]
    d = X.decisions({"mse_knn": same, "mse": same, "pdal": same, "arm_e": same}, {"dI": dI, "I": I}, storms)
    assert d["primary"]["ci"] == [0.0, 0.0] and not d["primary"]["passed"]


# ---- SHIPS-IR baselines -------------------------------------------------------------------------------------------

def _cases(storms, times, rng, missing_ir=()):
    rows = []
    for s, t in zip(storms, times):
        r = {"atcf_id": s, "time": pd.Timestamp(str(t)), "SHDC": rng.uniform(0, 30), "DSST": rng.uniform(25, 30),
             "COHC": rng.uniform(0, 120), "NOHC": np.nan, "RHMD": rng.uniform(30, 90), "VMPI": rng.uniform(100, 170),
             "VMAX": rng.uniform(30, 120), "ir_time_hhmm": 0.0}
        for name in E.IR_PREDICTORS:
            r[name] = np.nan if (s, t) in missing_ir else rng.normal()
        rows.append(r)
    return pd.DataFrame(rows)


def test_ships_arms_synthetic(monkeypatch):
    from tc_analogs import env_v1
    monkeypatch.setattr(env_v1, "K", 5)  # the synthetic database has only 20 storms
    rng = np.random.default_rng(1)
    n_tr, n_q = 120, 30
    tr_st = np.repeat([f"AL{i:02d}2020" for i in range(20)], 6)
    q_st = np.repeat([f"EP{i:02d}2023" for i in range(5)], 6)
    times = lambda n: np.array([f"2020-08-{1 + i // 4:02d}T{6 * (i % 4):02d}:00:00Z" for i in range(n)])  # noqa: E731
    TR = {"storm": tr_st, "time": times(n_tr), "I": rng.uniform(30, 140, n_tr), "dI": rng.normal(0, 15, n_tr)}
    TR["dI"][:15] = 35.0  # some RI cases for the classifier
    Q = {"storm": q_st, "time": times(n_q), "I": rng.uniform(30, 140, n_q), "dI": rng.normal(0, 15, n_q)}
    q_missing = {(Q["storm"][3], Q["time"][3])}
    cases_tr = _cases(TR["storm"], TR["time"], rng)
    cases_q = _cases(Q["storm"], Q["time"], rng, missing_ir=q_missing)
    H_tr, I12 = TR["I"] - rng.normal(0, 5, n_tr), Q["I"] - rng.normal(0, 5, n_q)
    I12[5] = np.nan  # no 12 h history
    ev = np.ones(n_q, bool)
    ev[7] = False
    embs_tr = [rng.normal(size=(n_tr, 8)).astype(np.float32) for _ in range(3)]
    embs_q = [rng.normal(size=(n_q, 8)).astype(np.float32) for _ in range(3)]
    small = {"learning_rate": 0.1, "max_iter": 20, "max_leaf_nodes": 7}
    cfg = {"ships_baselines": {"shipsir": {"seed": 0, "reg": small, "clf": small},
                               "shipsir_pdalrr": [{"seed": s, "reg": small, "clf": small} for s in range(3)]}}
    rows, arms, counts = X.ships_arms(TR, H_tr, Q, I12, ev, cases_tr, cases_q, embs_tr, embs_q, cfg)
    rows2, arms2, _ = X.ships_arms(TR, H_tr, Q, I12, ev, cases_tr, cases_q, embs_tr, embs_q, cfg)
    assert 3 not in rows and 5 not in rows and 7 not in rows and len(rows) == n_q - 3
    assert counts == {"n_train_rows": n_tr, "n_eval": n_q - 1, "n_complete": n_q - 3, "dropped_no_env": 0,
                      "dropped_missing_ir_only": 1, "dropped_no_12h_history": 1}
    assert len(arms["shipsir"]) == 1 and len(arms["shipsir_pdalrr"]) == 3
    for a in ("shipsir", "shipsir_pdalrr"):  # deterministic refit
        for r, r2 in zip(arms[a], arms2[a]):
            assert np.array_equal(r["dI24"], r2["dI24"]) and np.array_equal(r["p_ri"], r2["p_ri"])
            assert r["dI24"].shape == (len(rows),) and ((0 <= r["p_ri"]) & (r["p_ri"] <= 1)).all()


def test_ships_arms_needs_one_fit_per_pdal_seed():
    cfg = {"ships_baselines": {"shipsir": {"seed": 0, "reg": {}, "clf": {}}, "shipsir_pdalrr": [{}]}}
    rng = np.random.default_rng(0)
    st = np.repeat(["AL012020", "AL022020"], 3)
    t = np.array([f"2020-08-01T{6 * i:02d}:00:00Z" for i in range(3)] * 2)
    D = {"storm": st, "time": t, "I": np.full(6, 50.0), "dI": np.r_[0, 40, 0, 40, 0, 40.0]}
    c = _cases(st, t, rng)
    with pytest.raises(SystemExit, match="one SHIPS-IR"):
        X.ships_arms(D, D["I"] - 5, D, D["I"] - 5, np.ones(6, bool), c, c, [np.zeros((6, 2))] * 2,
                     [np.zeros((6, 2))] * 2, cfg)


def test_ships_arms_no_complete_query_is_unavailable_not_fatal():
    """No IR00 for the query years: the baselines are reported unavailable (n = 0) and nothing is fitted."""
    rng = np.random.default_rng(0)
    st = np.repeat(["AL012020", "AL022020"], 3)
    t = np.array([f"2020-08-01T{6 * i:02d}:00:00Z" for i in range(3)] * 2)
    D = {"storm": st, "time": t, "I": np.full(6, 50.0), "dI": np.r_[0, 40, 0, 40, 0, 40.0]}
    c_q = _cases(st, t, rng, missing_ir={(s, x) for s, x in zip(st, t)})
    cfg = {"ships_baselines": {"shipsir": None, "shipsir_pdalrr": None}}  # never reached
    rows, arms, counts = X.ships_arms(D, D["I"] - 5, D, D["I"] - 5, np.ones(6, bool), _cases(st, t, rng), c_q,
                                      [np.zeros((6, 2))] * 3, [np.zeros((6, 2))] * 3, cfg)
    assert len(rows) == 0 and arms is None
    assert counts["n_complete"] == 0 and counts["dropped_missing_ir_only"] == 6


def test_arm_e_refuses_window_mismatch(monkeypatch):
    from tc_analogs import v1, v2b
    monkeypatch.setattr(v2b, "single_frame_dataset", lambda ids: object())
    monkeypatch.setattr(v1, "window_table", lambda ds: (np.array(["AL012020"]), np.array(["t1"]), None, None))
    with pytest.raises(SystemExit, match="arm E windows differ"):
        X.arm_e_predict(["AL012020"], [], {"storm": np.array(["AL012020"]), "time": np.array(["t0"])}, None, None)


# ---- gated SHIPS test-year reader -----------------------------------------------------------------------------------

def test_load_test_refused_without_flag(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text(record(atcf="AL012024", date="240701") + record())
    files = {"AL": p, "EP": p}
    for flag in (False, None, 1, "yes"):
        with pytest.raises(ValueError, match="test years"):
            E.load_test(final_test_run=flag, files=files)
    df = E.load_test(final_test_run=True, basins=("AL",), files=files)
    assert list(df["atcf_id"]) == ["AL012024"]  # only the test years; the 2020 case is not returned


def test_load_never_reads_test_years():
    with pytest.raises(ValueError, match="test years"):
        E.load(range(2017, 2025))
    with pytest.raises(ValueError, match="test years"):
        E.load([2025])


# ---- preflight: arm E hashes ----------------------------------------------------------------------------------------

def _pinned(tmp_path, kinds=("pdal", "mse_baseline", "arm_e")):
    cfg = {"checkpoints": {}}
    for kind in kinds:
        cfg["checkpoints"][kind] = []
        for s in range(3):
            p = tmp_path / f"{kind}_s{s}" / "best.pt"
            p.parent.mkdir(parents=True)
            p.write_bytes(f"{kind}{s}".encode())
            cfg["checkpoints"][kind].append({"path": f"{kind}_s{s}/best.pt",
                                             "sha256": hashlib.sha256(f"{kind}{s}".encode()).hexdigest()})
    return cfg


def test_preflight_refuses_arm_e_hash_mismatch(tmp_path, monkeypatch):
    cfg = _pinned(tmp_path)
    monkeypatch.setattr(final_run, "CKPT_ROOT", tmp_path)
    feats = tmp_path / "mse_knn"
    feats.mkdir()
    for i in range(3):
        (feats / f"features_s{i}.npz").write_bytes(b"x")
    monkeypatch.setattr(final_run, "MSEKNN_DIR", feats)
    ships = tmp_path / "ships.txt"
    ships.write_text("x")
    monkeypatch.setattr(final_run.E, "FILES", {"AL": ships, "EP": ships})
    final_run.preflight("val", cfg, tmp_path / "out")  # all hashes match
    (tmp_path / "arm_e_s1" / "best.pt").write_bytes(b"tampered")
    with pytest.raises(SystemExit, match="SHA-256"):
        final_run.preflight("val", cfg, tmp_path / "out")


def test_preflight_refuses_second_test_run(tmp_path, monkeypatch):
    cfg = _pinned(tmp_path)
    monkeypatch.setattr(final_run, "CKPT_ROOT", tmp_path)
    feats = tmp_path / "mse_knn"
    feats.mkdir()
    for i in range(3):
        (feats / f"features_s{i}.npz").write_bytes(b"x")
    monkeypatch.setattr(final_run, "MSEKNN_DIR", feats)
    monkeypatch.setattr(final_run, "TEST_RECORD", None)  # the committed record has its own test
    out = tmp_path / "final_test"
    out.mkdir()
    (out / "results.json").write_text("{}")
    with pytest.raises(SystemExit, match="already been done"):
        final_run.preflight("test", cfg, out)
