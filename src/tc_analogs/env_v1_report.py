"""Markdown tables for docs/results/env_analogs_v1.md from <exports>/env_v1/results.json (no computation)."""
from __future__ import annotations

import json
import sys

import numpy as np

from tc_analogs.env_v1 import OUT

NAMES = {"persistence": "Persistence", "env": "env GBT", "shipsir": "SHIPS-IR GBT",
         "env+pdalrr": "env + analogs (PDAL-rr)", "env+mse": "env + analogs (MSE)",
         "shipsir+pdalrr": "SHIPS-IR + analogs (PDAL-rr)", "shipsir+mse": "SHIPS-IR + analogs (MSE)",
         "analogs_pdalrr": "Env-re-ranked PDAL analogs alone"}
MET = (("mae_all", "ΔI24 MAE", 2), ("mae_intensifying", "Intensifying", 2), ("mae_young", "< 48 h", 2),
       ("mae_ri", "RI cases", 1), ("brier", "RI Brier", 4), ("auc", "ROC-AUC", 3))


def f(p, c, m, nd):
    return f"{p[m]:.{nd}f} [{c[m][0]:.{nd}f}, {c[m][1]:.{nd}f}]"


def d(x, nd):
    lo, hi = x
    mark = "**" if (hi < 0 or lo > 0) else ""
    return f"{mark}[{lo:+.{nd}f}, {hi:+.{nd}f}]{mark}"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    r = json.load(open(OUT / "results.json"))
    out = [f"Validation eval windows: {r['n_eval']} of {r['eval_eligible']} (complete environment, SHIPS IR and 12 h "
           f"history; {r['eval_dropped_missing_ir']} dropped for missing IR only). Train rows: {r['n_train_rows']}. "
           f"Subgroups: {r['groups_n']}.", "",
           "| Arm | " + " | ".join(lab for _, lab, _ in MET) + " |", "|---|" + "---|" * len(MET)]
    for a, name in NAMES.items():
        out.append(f"| {name} | " + " | ".join(f(r["point"][a], r["ci"][a], m, nd) for m, _, nd in MET) + " |")
    out += ["", "Combined arm − no-image counterpart (paired 95% storm-bootstrap CI; bold = excludes zero):", "",
            "| Comparison | Δ ΔI24 MAE (point) | " + " | ".join(lab for _, lab, _ in MET) + " |",
            "|---|---|" + "---|" * len(MET)]
    for k, v in r["diff"].items():
        a, b = k.split("-")
        pt = r["point"][a]["mae_all"] - r["point"][b]["mae_all"]
        out.append(f"| {NAMES[a]} − {NAMES[b]} | {pt:+.2f} | " + " | ".join(d(v[m], nd) for m, _, nd in MET) + " |")
    out += ["", "Permutation importance of the analog inputs on validation (increase in ΔI24 MAE, kt, when the input "
                "is shuffled; mean of 3 seeds × 20 repeats):", "", "| Arm | " + " | ".join(
                    ("analog_dI24", "analog_p_ri", "analog_I_t", "analog_mean_dist")) + " |", "|---|---|---|---|---|"]
    for k, v in r["importance"].items():
        out.append(f"| {NAMES[k]} | " + " | ".join(f"{v[c]:+.3f}" for c in
                                                     ("analog_dI24", "analog_p_ri", "analog_I_t", "analog_mean_dist"))
                   + " |")
    out += ["", "Tuned GBT settings (grouped-by-storm 5-fold CV on train):", ""]
    for k, v in r["params"].items():
        out.append(f"- {NAMES[k]}: " + "; ".join(f"reg {p['reg']}, clf {p['clf']}" for p in v))
    print("\n".join(out))
    _ = np


if __name__ == "__main__":
    main()
