"""v2b_report.main end to end on synthetic result files (no real data; CPU): every table and figure is produced."""
import json

import numpy as np

from tc_analogs import v2b, v2b_report


def test_v2b_report_runs_on_synthetic_results(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    v1d, v2d, out = tmp_path / "v1", tmp_path / "v2", tmp_path / "v2b"
    n_tr, n_va = 300, 120
    tr_storms = np.repeat([f"AL{i:02d}2019" for i in range(60)], 5)
    va_storms = np.repeat([f"{'AL' if i < 6 else 'EP'}{i:02d}2023" for i in range(12)], 10)
    TR = {"storm": tr_storms, "time": np.array([f"t{i}" for i in range(n_tr)]), "I": rng.uniform(30, 150, n_tr),
          "dI": rng.normal(2, 18, n_tr)}
    VA = {"storm": va_storms, "time": np.array([f"v{i}" for i in range(n_va)]), "I": rng.uniform(30, 150, n_va),
          "dI": rng.normal(2, 18, n_va), "eval": rng.uniform(size=n_va) < 0.8, "basin": np.array([s[:2] for s in va_storms])}
    VA["dI"][::7] = 45.0  # RI cases in most storms
    v2d.mkdir()
    np.savez(v2d / "tables.npz", **{f"tr_{k}": v for k, v in TR.items()}, **{f"va_{k}": v for k, v in VA.items()})

    def knn_like(path, d=16, k=20, **extra):
        path.mkdir(parents=True)
        np.savez(path / "result.npz", dI24=VA["dI"] + rng.normal(0, 8, n_va), I_t=VA["I"] + rng.normal(0, 5, n_va),
                 p_ri=rng.uniform(size=n_va), top3=rng.integers(0, n_tr, (n_va, 3)), k=k,
                 dI24_k20=VA["dI"] + rng.normal(0, 8, n_va), best_epoch=3, val_emb=rng.normal(size=(n_va, d)),
                 tr_emb=rng.normal(size=(n_tr, d)), **extra)

    for s in (0, 1, 2):
        knn_like(v2d / f"pdal_l1_s{s}")
        (v2d / f"mse_s{s}").mkdir()
        np.savez(v2d / f"mse_s{s}" / "result.npz", dI24=VA["dI"] + rng.normal(0, 9, n_va), I_t=VA["I"],
                 p_ri=rng.uniform(size=n_va), best_epoch=2)
    knn_like(v2d / "frozen")
    (v2d / "baselines").mkdir()
    np.savez(v2d / "baselines" / "result.npz", persistence=np.zeros(n_va), trend=rng.normal(0, 15, n_va))
    for kind in ("mse", "pdal"):
        for lr in v2b.LRS:
            for s in ((0, 1, 2) if lr == 3e-4 else (0,)):
                p = out / v2b.job_name(kind, lr, s)
                sel = 10.0 if lr == 3e-4 else 11.0
                if kind == "pdal":
                    knn_like(p, best_sel=sel, epochs_run=12)
                else:
                    p.mkdir(parents=True)
                    np.savez(p / "result.npz", dI24=VA["dI"] + rng.normal(0, 9, n_va), I_t=VA["I"],
                             p_ri=rng.uniform(size=n_va), best_epoch=4, best_sel=sel, epochs_run=12)
    (out / "frozen").mkdir()
    np.savez(out / "frozen" / "result.npz", tr_emb=rng.normal(size=(n_tr, 32)) * 10, val_emb=rng.normal(size=(n_va, 32)) * 10)
    # Version 1 results (arm E table)
    kt = rng.uniform(30, 150, n_va)
    fix = rng.uniform(size=n_va) < 0.6
    base = dict(val_storms=va_storms, val_time=VA["time"], val_kt=kt, val_fix=fix)
    for name in ("A_s0", "A_s1", "A_s2", "B_s0", "B_s1", "B_s2", "C"):
        (v1d / name).mkdir(parents=True)
        np.savez(v1d / name / "result.npz", val_pred=kt + rng.normal(0, 7, n_va), best_epoch=5, **base)
    (v1d / "D").mkdir()
    np.savez(v1d / "D" / "result.npz", val_pred=kt + rng.normal(0, 9, n_va), unseen=np.unique(va_storms)[1:], **base)
    for tag in ("E", "E_mse"):
        for s in (0, 1, 2):
            (out / f"{tag}_s{s}").mkdir()
            np.savez(out / f"{tag}_s{s}" / "result.npz", val_pred=kt + rng.normal(0, 8, n_va), best_epoch=7, epochs=34,
                     **base)

    monkeypatch.setattr(v2b, "OUT", out)
    monkeypatch.setattr(v2b_report, "OUT", out)
    monkeypatch.setattr(v2b_report, "V2", v2d)
    monkeypatch.setattr(v2b_report, "V1", v1d)
    monkeypatch.setattr(v2b_report, "B", 50)
    v2b_report.main()
    md = (out / "results_tables.md").read_text(encoding="utf-8")
    assert "Main table" in md and "## AL" in md and "## EP" in md and "| E |" in md and "| E_mse |" in md
    res = json.loads((out / "results.json").read_text())
    assert res["lr"]["pdal"]["best"] == 3e-4 and len(res["seed_check"]["eval_mae"]) == 3
    assert set(res["grid"]["pdal"]) == {v2b_report.setting_name(s) for s in v2b_report.SETTINGS}
    assert (out / "roc_pr_ri.png").stat().st_size > 0 and (out / "reliability_ri_best.png").stat().st_size > 0
