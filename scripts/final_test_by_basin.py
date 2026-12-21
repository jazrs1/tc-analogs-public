"""Per-basin breakdown of the single 2024-2025 test run (descriptive only; no pass rule, no test claim).

The test run (`python -m tc_analogs.final_run --split test --final-test-run`, 2026-12-17) stores pooled numbers only.
This script reruns the same code path with the same hash-checked checkpoints, captures the per-window arms that
`final_run.main` passes to `arm_table` and `final_extras.decisions`, and recomputes them per basin (AL / EP, from
the ATCF storm ID). Nothing is trained, tuned or selected.

Safeguards:
- it writes to <exports>/final_test_by_basin/, never to <exports>/final_test/ (the spent run's results stay as
  they are);
- it first checks that the rerun reproduces the stored pooled decisions in final_test/results.json exactly, and
  stops if not.

    .venv\\Scripts\\python.exe scripts\\final_test_by_basin.py
"""
import json
import sys
import types
from pathlib import Path

import numpy as np

from tc_analogs import final_extras, final_run
from tc_analogs.paths import PATHS
from tc_analogs.v2b_report import arm_table as _arm_table

REAL = PATHS.exports
OUT = REAL / "final_test_by_basin"
STORED = json.loads((REAL / "final_test" / "results.json").read_text())
FIELDS = ("dI24", "p_ri", "I_t")
calls = {"arm_table": [], "decisions": []}


def arm_table_spy(arms, storms, true_dI, true_I, base_rate, *a, **kw):
    calls["arm_table"].append(dict(arms=arms, storms=np.asarray(storms), dI=np.asarray(true_dI),
                                   I=np.asarray(true_I), base_rate=base_rate, kw=kw))
    return _arm_table(arms, storms, true_dI, true_I, base_rate, *a, **kw)


_decisions = final_extras.decisions


def decisions_spy(arms, truth, storms, *a, **kw):
    calls["decisions"].append(dict(arms=arms, truth=truth, storms=np.asarray(storms)))
    return _decisions(arms, truth, storms, *a, **kw)


def sub(run, m):
    return {k: (None if run.get(k) is None else np.asarray(run[k])[m]) for k in FIELDS}


def main():
    # Redirect only the output directory: <exports>/final_test -> OUT/rerun; every other entry is the real one.
    OUT.mkdir(parents=True, exist_ok=True)

    class ExportsView:
        def __truediv__(self, name):
            return OUT / "rerun" if name == "final_test" else REAL / name

    scratch = OUT
    (OUT / "rerun").mkdir(exist_ok=True)
    final_run.PATHS = types.SimpleNamespace(exports=ExportsView())
    final_run.TEST_RECORD = None  # reproduces the recorded run (checked below) into its own folder
    final_run.arm_table = arm_table_spy
    final_extras.decisions = decisions_spy
    final_run.main(["--split", "test", "--final-test-run"])  # writes OUT/rerun/{results.json, tables.md}

    rerun = json.loads((scratch / "rerun" / "results.json").read_text())
    for k in ("primary", "secondary"):
        a, b = rerun["decisions"][k], STORED["decisions"][k]
        if a["point"] != b["point"] or a["ci"] != b["ci"]:
            raise SystemExit(f"rerun differs from the stored test run on {k}: {a['point']} {a['ci']} vs "
                             f"{b['point']} {b['ci']}")
    print("rerun reproduces the stored decisions exactly", flush=True)

    main_call, ofcl_call = calls["arm_table"][0], calls["arm_table"][2]
    ships_call = calls["arm_table"][3] if len(calls["arm_table"]) > 3 else None
    dec = calls["decisions"][0]
    res = {"note": "descriptive per-basin breakdown of the 2026-12-17 test run; not a test claim", "basins": {}}
    for basin in ("AL", "EP"):
        r = res["basins"][basin] = {}
        for name, c in (("main", main_call), ("ofcl", ofcl_call), ("ships", ships_call)):
            if c is None:
                continue
            m = np.char.startswith(c["storms"].astype(str), basin)
            arms = {a: [sub(x, m) for x in runs] for a, runs in c["arms"].items()}
            t = _arm_table(arms, c["storms"][m], c["dI"][m], c["I"][m], c["base_rate"], **c["kw"])
            r[name] = final_run.strip(t)
        m = np.char.startswith(dec["storms"].astype(str), basin)
        darms = {a: [sub(x, m) for x in runs] for a, runs in dec["arms"].items()}
        r["decisions_descriptive"] = _decisions(darms, {k: np.asarray(v)[m] for k, v in dec["truth"].items()},
                                                dec["storms"][m])
    json.dump(res, open(OUT / "results.json", "w"), indent=1,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))

    md = ["# Test run by basin (descriptive; the pooled rule comparisons are the only test claims)", ""]
    for basin, r in res["basins"].items():
        md += [f"## {basin}", "", "| Comparison (first − second) | First | Second | Difference [95% CI] |",
               "|---|---|---|---|"]
        for k, d in r["decisions_descriptive"].items():
            md.append(f"| {d['label']} | {d['first']:.2f} | {d['second']:.2f} | {d['point']:+.2f} "
                      f"[{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] |")
        md += ["", "| Set | Method | n (storms, RI) | ΔI24 MAE (kt) [95% CI] | Nowcast MAE (kt) |", "|---|---|---|---|---|"]
        for name, t in ((n, r[n]) for n in ("main", "ofcl", "ships") if n in r):
            for a, p in t["point"].items():
                ci = t["ci"][a]["dI_mae"]
                now = p["now_mae"][0]
                md.append(f"| {name} | {a} | {t['n']} ({t['n_storms']}, {t['n_ri']}) | {p['dI_mae'][0]:.2f} "
                          f"[{ci[0]:.2f}, {ci[1]:.2f}] | {'–' if not np.isfinite(now) else f'{now:.2f}'} |")
        md.append("")
    (OUT / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
