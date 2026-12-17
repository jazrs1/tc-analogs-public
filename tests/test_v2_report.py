"""v2_report.main end to end on synthetic result files (no real data, no GPU): every table and figure is produced."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from tc_analogs import v2_report


def test_report_runs_on_synthetic_results(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    out, sw, cfg = tmp_path / "out", tmp_path / "sw", tmp_path / "cfg"
    for d in (out, sw, cfg):
        d.mkdir()
    times = [f"2023-08-{d:02d}T{h:02d}:00:00Z" for d in range(1, 6) for h in (0, 6, 12, 18)]  # 20 per storm
    tr_storms, va_storms = ["AL011999", "EP021999", "AL031999"], ["AL042023", "EP052023"]
    for s in tr_storms + va_storms:
        np.save(sw / f"{s}.npy", rng.uniform(190, 300, (len(times), 8, 8)).astype(np.float32))
        pd.DataFrame({"time": times, "intensity_kt": np.linspace(40, 140, len(times))}).to_csv(sw / f"{s}.csv", index=False)
    pd.DataFrame({"atcf_id": tr_storms + va_storms, "name": ["ANA", "BUD", "CARL", "DON", "EVA"]}).to_csv(
        cfg / "analog_storms.csv", index=False)
    tr = {"storm": np.repeat(tr_storms, 20), "time": np.tile(times, 3), "I": rng.uniform(30, 150, 60),
          "dI": rng.uniform(-40, 60, 60)}
    n = 40
    va = {"storm": np.repeat(va_storms, 20), "time": np.tile(times, 2), "I": rng.uniform(30, 150, n),
          "dI": rng.uniform(-40, 60, n), "eval": rng.uniform(size=n) < 0.7, "basin": np.repeat(["AL", "EP"], 20)}
    np.savez(out / "tables.npz", **{f"tr_{k}": v for k, v in tr.items()}, **{f"va_{k}": v for k, v in va.items()})

    def knn_run(name, k=10):
        (out / name).mkdir()
        np.savez(out / name / "result.npz", dI24=va["dI"] + rng.normal(0, 8, n), I_t=va["I"] + rng.normal(0, 5, n),
                 p_ri=rng.uniform(size=n), top3=rng.integers(0, 60, (n, 3)), k=k, k_maes=json.dumps({"5": 1.0}),
                 train_s=60.0, lam=1.0)

    for name in ("pdal_l1_s0", "pdal_l1_s1", "pdal_l1_s2", "pdal_l0.5_s0", "pdal_l2_s0", "frozen"):
        knn_run(name)
    for s in (0, 1, 2):
        (out / f"mse_s{s}").mkdir()
        np.savez(out / f"mse_s{s}" / "result.npz", dI24=va["dI"] + rng.normal(0, 9, n), I_t=va["I"] + rng.normal(0, 6, n),
                 p_ri=rng.uniform(size=n), train_s=50.0, best_epoch=3)
    (out / "baselines").mkdir()
    np.savez(out / "baselines" / "result.npz", persistence=np.zeros(n), trend=rng.normal(0, 15, n),
             trend_fallback=rng.uniform(size=n) < 0.1, I_t_minus_12=va["I"])

    monkeypatch.setattr(v2_report, "OUT", out)
    monkeypatch.setattr(v2_report, "CONFIGS", cfg)
    monkeypatch.setattr(v2_report, "PATHS", SimpleNamespace(storm_windows=sw))
    v2_report.main()
    md = (out / "results_tables.md").read_text(encoding="utf-8")
    assert "PDAL λ=1 + kNN" in md and "Persistence" in md and "intensifying" in md and "EP (n=" in md
    res = json.loads((out / "results.json").read_text())
    assert res["best_lambda"] in ("pdal_l0.5_s0", "pdal_l1_s0", "pdal_l2_s0") and len(res["ri"]["pdal"]) == 3
    assert (out / "reliability_ri.png").stat().st_size > 0 and (out / "example_analogs.png").stat().st_size > 0
