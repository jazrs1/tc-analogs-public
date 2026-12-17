"""Version 3 report: ablation table (k=50 IDW retrieval, 3 seeds, storm-bootstrap CIs, paired differences against the
base) and the NHC OFCL comparison on the eval-eligible validation windows that have an official forecast.

Selection-set numbers (all 1,431 filtered validation windows) are reported beside the eval-window metrics because
the frozen configuration is chosen by a rule fixed in docs/results/frozen_config.md before the ablations ran.
The 2024-2025 test split is never read.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from tc_analogs import ofcl, v2, v2b, v3
from tc_analogs import v2b_metrics as M
from tc_analogs.v2_metrics import RI_KT
from tc_analogs.v2b_report import arm_table, load, neighbours

OUT = v3.OUT
NAMES = {"pdal": "Base: 2-D label, λ=1, 3 frames, scale-invariant PDAL", "label_1d": "Label: 1-D (intensity only)",
         "frames_1": "Input: single frame t", "lam_0.5": "λ = 0.5", "lam_2": "λ = 2",
         "loss_plain": "Loss: plain PDAL (eq. 1)", "loss_absolute": "Loss: absolute PDAL (eq. 5)",
         "loss_triplet": "Loss: triplet (same kNN)", "mse": "MSE + RI head, tuned (V2 follow-up)",
         "ofcl": "NHC official forecast (OFCL)", "persistence": "Persistence"}


def products(run, TR):
    idx, dist = neighbours(run["val_emb"], run["tr_emb"], TR)
    return M.weighted_products(idx, dist, TR["I"], TR["dI"], v3.K_REPORT, "idw")


def fmt_ci(t, a, m, nd):
    p, s = t["point"][a][m]
    lo, hi, _ = t["ci"][a][m]
    if not np.isfinite(p):
        return "–"
    sd = f" ± {s:.{nd}f}" if s else ""
    return f"{p:.{nd}f}{sd} [{lo:.{nd}f}, {hi:.{nd}f}]" if np.isfinite(lo) else f"{p:.{nd}f}{sd}"


def fmt_d(d, m, nd):
    lo, hi, _ = d[m]
    return "–" if not np.isfinite(lo) else f"[{lo:+.{nd}f}, {hi:+.{nd}f}]"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    T = np.load(v2.OUT / "tables.npz", allow_pickle=False)
    TR = {k[3:]: T[k] for k in T.files if k.startswith("tr_")}
    VA = {k[3:]: T[k] for k in T.files if k.startswith("va_")}
    ev = VA["eval"].astype(bool)
    base_rate = float((TR["dI"] >= RI_KT).mean())
    true_dI, true_I, storms = VA["dI"][ev], VA["I"][ev], VA["storm"][ev]

    names = ["base", *v3.ABLATIONS]
    done = {n: [v3.run_dir(n, s) / "result.npz" for s in v3.SEEDS] for n in names}
    done = {n: ps for n, ps in done.items() if all(p.exists() for p in ps)}
    prods = {n: [products(load(p), TR) for p in ps] for n, ps in done.items()}
    sel = {n: [float(np.abs(p["dI24"] - VA["dI"]).mean()) for p in pr] for n, pr in prods.items()}
    info = {n: {"best_epoch": [int(load(p)["best_epoch"]) for p in ps],
                "epochs_run": [int(load(p)["epochs_run"]) for p in ps]} for n, ps in done.items()}
    arms = {("pdal" if n == "base" else n): [{k: p[k][ev] for k in ("dI24", "p_ri", "I_t")} for p in pr]
            for n, pr in prods.items()}
    tab = arm_table(arms, storms, true_dI, true_I, base_rate, diffs=tuple(a for a in arms if a != "pdal"))

    md = ["# Version 3 ablations", "",
          f"PDAL at lr 1e-4, k = {v3.K_REPORT} inverse-distance retrieval unless the row changes it; 3 seeds (mean ± "
          f"seed std); {tab['n']} eval windows, {tab['n_storms']} storms, {tab['n_ri']} RI; [95% storm-bootstrap CI, "
          "1,000 resamples]. Selection MAE: dI24 MAE on all 1,431 filtered validation windows (the freeze rule).", "",
          "| Configuration | ΔI24 MAE (kt) | Nowcast MAE (kt) | RI Brier | RI ROC-AUC | selection ΔI24 MAE | best epochs |",
          "|---|---|---|---|---|---|---|"]
    for a in arms:
        n = "base" if a == "pdal" else a
        md.append(f"| {NAMES[a]} | {fmt_ci(tab, a, 'dI_mae', 2)} | {fmt_ci(tab, a, 'now_mae', 2)} | "
                  f"{fmt_ci(tab, a, 'brier', 4)} | {fmt_ci(tab, a, 'auc', 3)} | {np.mean(sel[n]):.2f} ± {np.std(sel[n]):.2f} | "
                  f"{info[n]['best_epoch']} |")
    md += ["", "Paired difference, configuration − base, 95% storm-bootstrap CI (negative MAE/Brier = configuration "
           "better; positive AUC = configuration better):", "",
           "| Configuration | ΔI24 MAE | Nowcast MAE | RI Brier | RI ROC-AUC |", "|---|---|---|---|---|"]
    for k, d in tab["diff_ci"].items():
        a = k.split("-", 1)[1]
        # arm_table stores base - arm; flip to arm - base
        flip = {m: (-d[m][1], -d[m][0], d[m][2]) for m in d}
        pt = {m: tab["point"][a][m][0] - tab["point"]["pdal"][m][0] for m in ("dI_mae", "now_mae", "brier", "auc")}
        md.append(f"| {NAMES[a]} | {pt['dI_mae']:+.2f} {fmt_d(flip, 'dI_mae', 2)} | {pt['now_mae']:+.2f} "
                  f"{fmt_d(flip, 'now_mae', 2)} | {pt['brier']:+.4f} {fmt_d(flip, 'brier', 4)} | {pt['auc']:+.3f} "
                  f"{fmt_d(flip, 'auc', 3)} |")

    # base RI threshold (F1 on validation, seeds pooled) for the frozen config
    y = true_dI >= RI_KT
    p_pool = np.concatenate([r["p_ri"] for r in arms["pdal"]])
    thr = M.best_f1_threshold(p_pool, np.tile(y, len(arms["pdal"])))
    c = M.contingency_at(p_pool, np.tile(y, len(arms["pdal"])), thr)
    md += ["", f"Base RI alert threshold, F1-best on validation with seeds pooled: {thr:.3f} (hit rate "
           f"{c['hit_rate']:.2f}, false-alarm ratio {c['false_alarm_ratio']:.2f}, POFD {c['false_alarm_rate']:.3f}, "
           f"F1 {c['f1']:.2f})."]

    # OFCL comparison
    v0, v24 = ofcl.match(storms, VA["time"][ev])
    ok = np.isfinite(v0) & np.isfinite(v24)
    o_dI = v24 - v0
    mse_runs = [load(v2b.OUT / v2b.job_name("mse", 3e-4, s) / "result.npz") for s in v3.SEEDS]
    cmp_arms = {"pdal": [{k: r[k][ok] for k in ("dI24", "p_ri", "I_t")} for r in arms["pdal"]],
                "mse": [{"dI24": r["dI24"][ev][ok], "p_ri": r["p_ri"][ev][ok], "I_t": r["I_t"][ev][ok]} for r in mse_runs],
                "ofcl": [{"dI24": o_dI[ok], "p_ri": (o_dI[ok] >= RI_KT).astype(float), "I_t": v0[ok]}],
                "persistence": [{"dI24": np.zeros(ok.sum()), "p_ri": np.zeros(ok.sum()), "I_t": None}]}
    ct = arm_table(cmp_arms, storms[ok], true_dI[ok], true_I[ok], base_rate, diffs=("mse", "ofcl", "persistence"))
    # 24 h intensity forecast: OFCL VMAX(24) vs PDAL nowcast + PDAL dI24 (no best-track input) vs best track t+24
    I24 = (true_I + true_dI)[ok]
    i24 = {"ofcl": float(np.abs(v24[ok] - I24).mean()),
           "pdal": float(np.mean([np.abs(r["I_t"] + r["dI24"] - I24).mean() for r in cmp_arms["pdal"]])),
           "mse": float(np.mean([np.abs(r["I_t"] + r["dI24"] - I24).mean() for r in cmp_arms["mse"]]))}
    ofcl_thr = M.contingency_at(cmp_arms["ofcl"][0]["p_ri"], y[ok], 0.5)
    md += ["", f"## NHC official forecast (OFCL) on the eval windows that have one: {int(ok.sum())} of {len(ok)} "
           f"windows, {len(set(storms[ok]))} storms, {int(y[ok].sum())} RI", "",
           "| Arm | ΔI24 MAE (kt) | Nowcast / initial-intensity MAE (kt) | 24 h intensity MAE (kt) | RI Brier | RI ROC-AUC |",
           "|---|---|---|---|---|---|"]
    for a in ("pdal", "mse", "ofcl", "persistence"):
        md.append(f"| {NAMES[a]} | {fmt_ci(ct, a, 'dI_mae', 2)} | {fmt_ci(ct, a, 'now_mae', 2)} | "
                  f"{(f'{i24[a]:.2f}' if a in i24 else '–')} | {fmt_ci(ct, a, 'brier', 4)} | {fmt_ci(ct, a, 'auc', 3)} |")
    d = ct["diff_ci"]["pdal-ofcl"]
    md += ["", f"PDAL − OFCL ΔI24 MAE: {ct['point']['pdal']['dI_mae'][0] - ct['point']['ofcl']['dI_mae'][0]:+.2f} kt "
           f"{fmt_d(d, 'dI_mae', 2)}. OFCL as a yes/no RI forecast (ΔI24 ≥ 30 kt): hit rate {ofcl_thr['hit_rate']:.2f}, "
           f"false-alarm ratio {ofcl_thr['false_alarm_ratio']:.2f}.",
           "OFCL's initial intensity is its real-time tau-0 estimate; the 24 h intensity of PDAL and MSE is their own "
           "nowcast plus ΔI24 (no best-track input). Unmatched windows: no OFCL at t or at tau 24 (Dora after it "
           "crossed into the West Pacific, and times before the first or after the last advisory)."]
    (OUT / "results_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    json.dump({"ablation": tab, "selection_mae": sel, "info": info, "ri_threshold": thr, "ri_threshold_stats": c,
               "ofcl": ct, "ofcl_matched": int(ok.sum()), "i24_mae": i24, "ofcl_ri_at_50": ofcl_thr},
              open(OUT / "results.json", "w"), indent=1,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    print("\n".join(md))


if __name__ == "__main__":
    main()
