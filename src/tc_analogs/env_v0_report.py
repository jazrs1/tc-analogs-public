"""Markdown tables for docs/results/env_analogs_v0.md from <exports>/env_v0/results.json (no computation)."""
from __future__ import annotations

import json
import sys

import numpy as np

from tc_analogs.env_v0 import OUT

GROUPS = (("all", "ΔI24 MAE, all"), ("intensifying", "intensifying"), ("young", "< 48 h"), ("ri", "RI cases"))


def ci(x, nd=2):
    return "–" if x is None or not np.isfinite(x[0]) else f"[{x[0]:+.{nd}f}, {x[1]:+.{nd}f}]"


def val(p, c, m, nd=2):
    s = f"{p[m]:.{nd}f}"
    return s + (f" [{c[m][0]:.{nd}f}, {c[m][1]:.{nd}f}]" if c and m in c else "")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    r = json.load(open(OUT / "results.json"))
    out = ["## Coverage (COHC set)", "",
           "| Split | Basin | Year | Windows | Complete (all windows) | Eval windows | Complete (eval) |",
           "|---|---|---|---|---|---|---|"]
    for c in r["coverage"]:
        ce = "–" if c["eval"] == 0 else f"{100 * c['complete_eval']:.0f}%"
        out.append(f"| {c['split']} | {c['basin']} | {c['year']} | {c['windows']} | {100 * c['complete_all']:.0f}% | "
                   f"{c['eval']} | {ce} |")
    n = {(c["split"], c["basin"], c["year"]): c for c in r["coverage_nohc"]}
    out += ["", "NOHC instead of COHC, complete share of eval windows: " + ", ".join(
        f"{k[0]} {k[1]} {k[2]} {100 * v['complete_eval']:.0f}%" for k, v in n.items() if v["eval"]), ""]
    out += ["## Evaluation windows", "", "```", json.dumps(r["eval_windows"], indent=1), json.dumps(r["groups_n"]), "```",
            ""]
    g = r["grid"]
    base = {"PDAL + kNN (w = 0)": g["pdal|k50|w0.0|env6|combined"],
            "MSE features + kNN (w = 0)": g["mse_features|k50|w0.0|env6|combined"]}
    out += ["## Baselines on the same windows", "",
            "| Arm | " + " | ".join(lab for _, lab in GROUPS) + " | RI Brier | ROC-AUC |",
            "|---|" + "---|" * (len(GROUPS) + 2)]
    rows = [(k, v["point"], v["ci"]) for k, v in base.items()]
    rows += [(a, r["env_points"][a], r["env_ci"][a]) for a in ("env_lin", "env_gbt", "persistence")]
    for name, p, c in rows:
        out.append(f"| {name} | " + " | ".join(val(p, c, f"mae_{gk}") for gk, _ in GROUPS) +
                   f" | {val(p, c, 'brier', 4)} | {val(p, c, 'auc', 3)} |")
    out += ["", "## Re-ranking grid", "",
            "Point values; differences are candidate − reference, ΔI24 MAE (kt), paired 95% storm-bootstrap CI.", "",
            "| Embedding | k | w | Predictors | Weights | ΔI24 MAE | Intensifying | < 48 h | RI cases | Brier | AUC | "
            "− w = 0 (all) | − w = 0 (intensifying) | − w = 0 (RI) | − w = 0 env-db (all) | − env_lin (all) | "
            "− env_gbt (all) |", "|---|" * 1 + "---|" * 16]
    for key, v in g.items():
        emb, k, w, envset, wb = key.split("|")
        p = v["point"]
        dw = v["vs_w0"] or {}
        out.append(
            f"| {emb} | {k[1:]} | {w[1:]} | {envset} | {wb} | {p['mae_all']:.2f} | {p['mae_intensifying']:.2f} | "
            f"{p['mae_young']:.2f} | {p['mae_ri']:.1f} | {p['brier']:.4f} | {p['auc']:.3f} | "
            f"{ci(dw.get('mae_all'))} | {ci(dw.get('mae_intensifying'))} | {ci(dw.get('mae_ri'))} | "
            f"{ci((v['vs_w0_envdb'] or {}).get('mae_all'))} | {ci(v['vs_env_lin']['mae_all'])} | "
            f"{ci(v['vs_env_gbt']['mae_all'])} |")
    out += ["", f"w = 0 reproduction (max |ΔI24| difference against the stored products): "
                f"{r['w0_reproduction_maxdiff']}"]
    print("\n".join(out))


if __name__ == "__main__":
    main()
