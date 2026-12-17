"""Version 2 follow-up report: seed check, lr tuning, retrieval grid (k x weighting), hedging-proof metrics with
storm-bootstrap CIs (overall and per basin), ROC / PR / reliability figures, and arm E for the Version 1 table.

Evaluation set: validation eval-eligible windows (t and t+24 h at best-track fixes) for Version 2; validation
windows anchored at a best-track fix for Version 1 (the same 568 windows). Selection of lr, k and weighting uses
all filtered validation windows (the early-stopping set), so every trained arm's numbers are optimistic. The
2024-2025 test split is never read.

Bootstrap: B storm resamples with replacement (same resamples for every arm, so differences are paired); for
multi-seed arms the metric is averaged over seeds inside each resample; 95% percentile intervals; resamples where a
metric is undefined (no RI case drawn) are dropped and counted. Per basin: storms resampled within the basin.
"""
from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from tc_analogs import v2, v2b  # noqa: E402
from tc_analogs.analog import category, metrics  # noqa: E402
from tc_analogs.paths import CONFIGS, PATHS  # noqa: E402
from tc_analogs.v2_metrics import RI_KT, knn_neighbors  # noqa: E402
from tc_analogs import v2b_metrics as M  # noqa: E402

OUT = v2b.OUT
V2 = v2.OUT
V1 = PATHS.exports / "pdal_v1"
B = 1000
KS = (3, 5, 10, 20, 50)
TAUS = (0.02, 0.05, 0.1, 0.2)
SETTINGS = [(k, "idw", None) for k in KS] + [(k, "softmax", t) for k in KS for t in TAUS]
COLORS = {"pdal": "#2a78d6", "mse": "#eb6834", "frozen": "#1baf7a", "trend": "#eda100", "persistence": "#6250d6"}
NAMES = {"pdal": "PDAL λ=1 tuned + kNN (grid best)", "pdal_idw": "PDAL λ=1 tuned + kNN (IDW, tuned k)",
         "mse": "MSE + RI head, tuned", "frozen": "Frozen ImageNet + kNN (grid best)",
         "frozen_raw": "Frozen ImageNet + kNN (raw, IDW; V2)", "pdal_v2": "PDAL λ=1 untuned (V2)",
         "mse_v2": "MSE untuned (V2)", "trend": "12 h trend", "persistence": "Persistence"}
HEAD = ["dI_mae", "dI_skill", "dI_mae_ri", "dI_sd_pred", "now_mae", "brier", "bss", "auc", "ap"]
TEXT, TEXT2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"


def load(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def setting_name(s):
    k, w, t = s
    return f"k={k} IDW" if w == "idw" else f"k={k} softmax τ={t}"


# ---- retrieval --------------------------------------------------------------------------------------------------

def neighbours(va_emb, tr_emb, TR, normalize=False):
    q, d = torch.as_tensor(va_emb, dtype=torch.float32), torch.as_tensor(tr_emb, dtype=torch.float32)
    if normalize:
        q, d = torch.nn.functional.normalize(q, dim=1), torch.nn.functional.normalize(d, dim=1)
    if torch.cuda.is_available():
        q = q.cuda()
    return knn_neighbors(q, d, TR["storm"], max(KS))


def grid(nbrs, TR, VA, ev, base_rate):
    """{setting: [per-run dict of selection MAE, eval dI24 MAE, Brier, AUC, products]}"""
    y = VA["dI"][ev] >= RI_KT
    res = {}
    for s in SETTINGS:
        rows = []
        for idx, dist in nbrs:
            p = M.weighted_products(idx, dist, TR["I"], TR["dI"], s[0], s[1], s[2])
            rows.append({"sel_mae": float(np.abs(p["dI24"] - VA["dI"]).mean()),
                         "mae": float(np.abs(p["dI24"][ev] - VA["dI"][ev]).mean()),
                         "brier": M.brier(p["p_ri"][ev], y), "auc": M.roc_auc(p["p_ri"][ev], y), "prods": p})
        res[s] = rows
    return res


def best_setting(g):
    return min(g, key=lambda s: np.mean([r["sel_mae"] for r in g[s]]))


# ---- metrics with CIs ---------------------------------------------------------------------------------------------

def run_metrics(run, ix, true_dI, true_I, base_rate, mae_pers):
    return M.forecast_metrics(run["dI24"][ix], true_dI[ix], None if run.get("p_ri") is None else run["p_ri"][ix],
                              mae_pers, base_rate, None if run.get("I_t") is None else run["I_t"][ix], true_I[ix])


def arm_table(arms, storms, true_dI, true_I, base_rate, sel=None, diffs=("mse", "frozen", "frozen_raw", "persistence", "trend")):
    """Point metrics (seed mean, seed std), bootstrap CIs and paired PDAL - X differences for the windows `sel`."""
    sel = np.arange(len(true_dI)) if sel is None else np.flatnonzero(sel)
    pers_mae = lambda ix: float(np.abs(true_dI[ix]).mean())  # noqa: E731  (persistence forecasts dI24 = 0)
    point, thr = {}, {}
    for a, runs in arms.items():
        ms_ = [run_metrics(r, sel, true_dI, true_I, base_rate, pers_mae(sel)) for r in runs]
        point[a] = {m: (float(np.mean([x[m] for x in ms_ if m in x])) if m in ms_[0] else np.nan,
                        float(np.std([x[m] for x in ms_])) if m in ms_[0] and len(ms_) > 1 else 0.0)
                    for m in ("dI_mae", "dI_rmse", "dI_bias", *HEAD, "dI_sd_obs", "n", "n_ri")}
        if runs[0].get("p_ri") is not None:  # F1-best threshold per run on these windows (optimistic)
            y = true_dI[sel] >= RI_KT
            t = [M.best_f1_threshold(r["p_ri"][sel], y) for r in runs]
            c = [M.contingency_at(r["p_ri"][sel], y, tt) for r, tt in zip(runs, t)]
            c50 = [M.contingency_at(r["p_ri"][sel], y, 0.5) for r in runs]
            thr[a] = {"thr": t, **{m: float(np.nanmean([x[m] for x in c])) for m in
                                   ("hit_rate", "false_alarm_ratio", "false_alarm_rate", "f1")},
                      "at50": {m: float(np.nanmean([x[m] for x in c50])) for m in
                               ("hit_rate", "false_alarm_ratio", "false_alarm_rate")}}
    boots = M.storm_bootstrap(storms[sel], n=B, seed=0)
    samp = {a: {m: [] for m in HEAD} for a in arms}
    dsamp = {f"pdal-{d}": {m: [] for m in ("dI_mae", "brier", "now_mae", "auc")} for d in diffs if d in arms}
    for b in boots:
        ix = sel[b]
        pm = pers_mae(ix)
        cur = {}
        for a, runs in arms.items():
            ms_ = [run_metrics(r, ix, true_dI, true_I, base_rate, pm) for r in runs]
            cur[a] = {m: float(np.mean([x[m] for x in ms_])) if m in ms_[0] else np.nan for m in HEAD}
            for m in HEAD:
                samp[a][m].append(cur[a][m])
        for d in diffs:
            if d in arms:
                for m in dsamp[f"pdal-{d}"]:
                    dsamp[f"pdal-{d}"][m].append(cur["pdal"][m] - cur[d][m])
    cis = {a: {m: M.ci(v) for m, v in d.items()} for a, d in samp.items()}
    dcis = {k: {m: M.ci(v) for m, v in d.items()} for k, d in dsamp.items()}
    return {"point": point, "ci": cis, "diff_ci": dcis, "threshold": thr, "n": len(sel),
            "n_storms": len(set(storms[sel])), "n_ri": int((true_dI[sel] >= RI_KT).sum())}


def f(x, nd=1, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def cell(t, a, m, nd=1, sign=False):
    p, s = t["point"][a][m]
    if np.isnan(p):
        return "–"
    lo, hi, _ = t["ci"][a].get(m, (np.nan, np.nan, 0))
    seed = f" ± {s:.{nd}f}" if s else ""
    return f"{f(p, nd, sign)}{seed} [{f(lo, nd, sign)}, {f(hi, nd, sign)}]" if np.isfinite(lo) else f(p, nd, sign) + seed


def main_table_md(t, arms, title):
    md = [title, "", "| Arm | ΔI24 MAE | MAE skill vs persistence | MAE on RI cases | forecast SD (obs "
          f"{t['point']['persistence']['dI_sd_obs'][0]:.1f}) | Nowcast MAE | Brier | BSS | ROC-AUC | AP |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        md.append(f"| {NAMES[a]} | {cell(t, a, 'dI_mae')} | {cell(t, a, 'dI_skill', 3, True)} | "
                  f"{cell(t, a, 'dI_mae_ri')} | {f(t['point'][a]['dI_sd_pred'][0])} | {cell(t, a, 'now_mae')} | "
                  f"{cell(t, a, 'brier', 3)} | {cell(t, a, 'bss', 3, True)} | {cell(t, a, 'auc', 3)} | "
                  f"{cell(t, a, 'ap', 3)} |")
    md += ["", "Paired differences PDAL (grid best) − arm, 95% storm-bootstrap CI (negative ΔI24 MAE / nowcast MAE /"
           " Brier = PDAL better; positive AUC = PDAL better):", "",
           "| vs | ΔI24 MAE | Nowcast MAE | Brier | ROC-AUC |", "|---|---|---|---|---|"]
    for k, d in t["diff_ci"].items():
        a = k.split("-", 1)[1]
        pt = {m: t["point"]["pdal"][m][0] - t["point"][a][m][0] for m in ("dI_mae", "now_mae", "brier", "auc")}
        md.append(f"| {NAMES[a]} | " + " | ".join(
            f"{f(pt[m], nd, True)} [{f(d[m][0], nd, True)}, {f(d[m][1], nd, True)}]" if np.isfinite(d[m][0]) else "–"
            for m, nd in (("dI_mae", 2), ("now_mae", 2), ("brier", 4), ("auc", 3))) + " |")
    md += ["", "RI threshold chosen on these windows by F1 (optimistic), and at 50%:", "",
           "| Arm | threshold(s) | F1 | hit rate | false-alarm ratio | false-alarm rate (POFD) | hit rate @50% | "
           "FAR ratio @50% |", "|---|---|---|---|---|---|---|---|"]
    for a, d in t["threshold"].items():
        md.append(f"| {NAMES[a]} | {', '.join(f'{x:.2f}' for x in d['thr'])} | {d['f1']:.2f} | {d['hit_rate']:.2f} | "
                  f"{d['false_alarm_ratio']:.2f} | {d['false_alarm_rate']:.3f} | {f(d['at50']['hit_rate'], 2)} | "
                  f"{f(d['at50']['false_alarm_ratio'], 2)} |")
    drop = {a: t["ci"][a]["auc"][2] for a in arms if np.isfinite(t["point"][a]["auc"][0])}
    md += ["", f"Bootstrap resamples with no RI case (AUC/AP undefined, dropped): {max(drop.values()) if drop else 0} "
           f"of {B}."]
    return md


# ---- seed check -------------------------------------------------------------------------------------------------

def seed_check(T, ev):
    out = {}
    runs = [load(V2 / f"pdal_l1_s{s}" / "result.npz") for s in (0, 1, 2)]
    true = T["va_dI"]
    out["eval_mae"] = [round(float(np.abs(r["dI24"][ev] - true[ev]).mean()), 3) for r in runs]
    out["eval_mae_k20"] = [round(float(np.abs(r["dI24_k20"][ev] - true[ev]).mean()), 3) for r in runs]
    out["sel_mae"] = [round(float(np.abs(r["dI24"] - true).mean()), 3) for r in runs]
    out["k"] = [int(r["k"]) for r in runs]
    p = np.stack([r["dI24"][ev] for r in runs])
    out["pred_corr"] = [round(float(np.corrcoef(p[i], p[j])[0, 1]), 3) for i, j in ((0, 1), (0, 2), (1, 2))]
    out["pred_mean_abs_diff"] = [round(float(np.abs(p[i] - p[j]).mean()), 2) for i, j in ((0, 1), (0, 2), (1, 2))]
    out["top3_identical_share"] = round(float(np.mean([(runs[0]["top3"][ev] == r["top3"][ev]).all(1).mean()
                                                       for r in runs[1:]])), 4)
    out["pred_sd"] = [round(float(x.std()), 2) for x in p]
    out["obs_sd"] = round(float(true[ev].std()), 2)
    out["best_epoch"] = [int(r["best_epoch"]) for r in runs]
    return out


# ---- arm E (Version 1) ------------------------------------------------------------------------------------------

def arm_e_tables():
    ref = load(V1 / "A_s0" / "result.npz")
    fix, kt, storms = ref["val_fix"].astype(bool), ref["val_kt"], ref["val_storms"]
    D = load(V1 / "D" / "result.npz")
    unseen = np.isin(storms, D["unseen"])
    runs = {"A": [load(V1 / f"A_s{s}" / "result.npz") for s in (0, 1, 2)],
            "B": [load(V1 / f"B_s{s}" / "result.npz") for s in (0, 1, 2)], "C": [load(V1 / "C" / "result.npz")],
            "D": [D]}
    for tag in ("E", "E_mse"):
        rs = [OUT / f"{tag}_s{s}" / "result.npz" for s in (0, 1, 2)]
        if all(p.exists() for p in rs):
            runs[tag] = [load(p) for p in rs]
    for a, rs in runs.items():
        for r in rs:
            if not ((r["val_storms"] == storms).all() and (r["val_kt"] == kt).all()):
                raise ValueError(f"arm {a}: validation windows differ from arm A's")
    out = {}
    for subset, m in (("all", fix), ("unseen", fix & unseen)):
        ix = np.flatnonzero(m)
        boots = M.storm_bootstrap(storms[ix], n=B, seed=0)
        res = {}
        for a, rs in runs.items():
            if a == "D" and subset == "all":
                continue
            P = [r["val_pred"] for r in rs]
            per = [{"all": metrics(p[ix], kt[ix]), ">=113": metrics(p[ix][kt[ix] >= 113], kt[ix][kt[ix] >= 113]),
                    **{c: metrics(p[ix][category(kt[ix]) == c], kt[ix][category(kt[ix]) == c]) for c in
                       ("TS", "C1", "C2", "C3", "C4", "C5")}} for p in P]
            mae_b = [np.mean([np.abs(p[ix][b] - kt[ix][b]).mean() for p in P]) for b in boots]
            res[a] = {"per_seed": per, "mae_ci": M.ci(mae_b)[:2], "mae_boot": mae_b,
                      "best_epoch": [int(r["best_epoch"]) for r in rs] if "best_epoch" in rs[0] else None}
        for a in list(res):
            if a != "A":
                d = np.asarray(res["A"]["mae_boot"]) - np.asarray(res[a]["mae_boot"])
                res[a]["A_minus_mae_ci"] = M.ci(d)[:2]
        for a in res:
            res[a].pop("mae_boot")
        out[subset] = {"n": int(len(ix)), "n_storms": int(len(set(storms[ix]))), "arms": res}
    if "E" in runs:
        out["E_epochs"] = int(runs["E"][0]["epochs"])
    return out


def arm_e_md(e):
    md = []
    for subset in ("all", "unseen"):
        d = e[subset]
        md += ["", f"Version 1 nowcast, {subset} ({d['n']} windows, {d['n_storms']} storms); seed mean ± std, "
               "[95% storm-bootstrap CI of MAE], A − arm MAE CI:", "",
               "| Arm | MAE | RMSE | Bias | Bias ≥113 kt | A − arm MAE | best epochs |", "|---|---|---|---|---|---|---|"]
        for a, r in d["arms"].items():
            def ms(key, m):
                v = [x[key][m] for x in r["per_seed"]]
                return f"{np.mean(v):+.1f}" if m == "bias" else f"{np.mean(v):.1f}", (
                    f" ± {np.std(v):.1f}" if len(v) > 1 else "")
            mae, rmse, bias, b113 = ms("all", "mae"), ms("all", "rmse"), ms("all", "bias"), ms(">=113", "bias")
            lo, hi = r["mae_ci"]
            dd = r.get("A_minus_mae_ci")
            md.append(f"| {a} | {mae[0]}{mae[1]} [{lo:.1f}, {hi:.1f}] | {rmse[0]}{rmse[1]} | {bias[0]}{bias[1]} | "
                      f"{b113[0]}{b113[1]} | {'–' if dd is None else f'[{dd[0]:+.2f}, {dd[1]:+.2f}]'} | "
                      f"{r['best_epoch'] if r['best_epoch'] else '–'} |")
        md += ["", "Bias by category (kt):", "", "| Arm | TS | C1 | C2 | C3 | C4 | C5 |", "|---|---|---|---|---|---|---|"]
        for a, r in d["arms"].items():
            md.append(f"| {a} | " + " | ".join(
                f"{np.nanmean([x[c]['bias'] for x in r['per_seed']]):+.1f}" for c in ("TS", "C1", "C2", "C3", "C4", "C5"))
                + " |")
    return md


def major_bias(preds, true, storms, ref, major):
    """Bias on the windows `major` (intensity at t >= 113 kt) per arm (seed mean), storm-bootstrap CI over the storms
    with such windows, and the paired CI of ref - arm. preds: {arm: [per-seed predictions of `true`]}."""
    m = np.flatnonzero(major)
    boots = M.storm_bootstrap(storms[m], n=B, seed=0)
    bias = lambda a, ix: float(np.mean([np.mean(p[ix] - true[ix]) for p in preds[a]]))  # noqa: E731
    samples = {a: np.array([bias(a, m[b]) for b in boots]) for a in preds}
    out = {"n": int(len(m)), "n_storms": int(len(set(storms[m])))}
    for a in preds:
        out[a] = {"bias": bias(a, m), "ci": M.ci(samples[a])[:2]}
        if a != ref:
            out[a]["ref_minus_ci"] = M.ci(samples[ref] - samples[a])[:2]
    return out


def major_md(title, d, ref):
    md = ["", f"{title} ({d['n']} windows, {d['n_storms']} storms); [95% storm-bootstrap CI]; {ref} − arm:", "",
          "| Arm | Bias | " + f"{ref} − arm |", "|---|---|---|"]
    for a, v in d.items():
        if isinstance(v, dict):
            r = v.get("ref_minus_ci")
            md.append(f"| {NAMES.get(a, a)} | {v['bias']:+.1f} [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}] | "
                      + ("–" if r is None else f"[{r[0]:+.1f}, {r[1]:+.1f}]") + " |")
    return md


# ---- figures ----------------------------------------------------------------------------------------------------

def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def curves_figure(arms, y):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4), facecolor=SURFACE)
    for ax in (a1, a2):
        style(ax)
    a1.plot([0, 1], [0, 1], color=TEXT2, linestyle="--", linewidth=1)
    a2.axhline(y.mean(), color=TEXT2, linestyle="--", linewidth=1)
    for a in ("pdal", "mse", "frozen", "trend"):
        for i, r in enumerate(arms[a]):
            fpr, tpr = M.roc_curve(r["p_ri"], y)
            rec, prec = M.pr_curve(r["p_ri"], y)
            kw = dict(color=COLORS[a], linewidth=2 if i == 0 else 1, alpha=1 if i == 0 else 0.45,
                      label=NAMES[a] if i == 0 else None)
            a1.plot(fpr, tpr, **kw)
            a2.step(rec, prec, where="post", **kw)
    a1.set_xlabel("False-alarm rate (POFD)", fontsize=8, color=TEXT2)
    a1.set_ylabel("Hit rate (POD)", fontsize=8, color=TEXT2)
    a1.set_title("RI ROC (thin lines: other seeds)", fontsize=9, color=TEXT)
    a2.set_xlabel("Recall (hit rate)", fontsize=8, color=TEXT2)
    a2.set_ylabel("Precision", fontsize=8, color=TEXT2)
    a2.set_title(f"RI precision-recall (dashed: base rate {y.mean():.3f})", fontsize=9, color=TEXT)
    a1.legend(fontsize=7, frameon=False, labelcolor=TEXT, loc="lower right")
    for ax in (a1, a2):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(OUT / "roc_pr_ri.png", dpi=150)
    plt.close(fig)


def reliability_figure(arms, y, best):
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(5.5, 6.5), height_ratios=(3, 1), sharex=True, facecolor=SURFACE)
    style(ax)
    style(axh)
    ax.plot([0, 1], [0, 1], color=TEXT2, linestyle="--", linewidth=1)
    edges = np.linspace(0, 1, 11)
    for i, a in enumerate(("pdal", "mse", "frozen")):
        p = np.concatenate([r["p_ri"] for r in arms[a]])
        oo = np.tile(y.astype(float), len(arms[a]))
        b = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
        mp = [p[b == j].mean() if (b == j).any() else np.nan for j in range(10)]
        of = [oo[b == j].mean() if (b == j).any() else np.nan for j in range(10)]
        ax.plot(mp, of, marker="o", markersize=5, linewidth=2, color=COLORS[a], label=NAMES[a])
        axh.bar(edges[:-1] + 0.005 + i * 0.031, np.bincount(b, minlength=10) / len(arms[a]), 0.028,
                color=COLORS[a], align="edge")
    ax.set_ylabel("Observed RI frequency", fontsize=8, color=TEXT2)
    ax.set_title(f"RI reliability, PDAL at {setting_name(best)} (seeds pooled)", fontsize=9, color=TEXT)
    ax.legend(fontsize=7, frameon=False, labelcolor=TEXT)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    axh.set_xlabel("Forecast RI probability (10 bins)", fontsize=8, color=TEXT2)
    axh.set_ylabel("Windows per run", fontsize=8, color=TEXT2)
    axh.set_yscale("log")
    fig.tight_layout()
    fig.savefig(OUT / "reliability_ri_best.png", dpi=150)
    plt.close(fig)


# ---- main -------------------------------------------------------------------------------------------------------

def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    T = np.load(V2 / "tables.npz", allow_pickle=False)
    TR = {k[3:]: T[k] for k in T.files if k.startswith("tr_")}
    VA = {k[3:]: T[k] for k in T.files if k.startswith("va_")}
    ev = VA["eval"].astype(bool)
    base_rate = float((TR["dI"] >= RI_KT).mean())
    res = {"seed_check": seed_check(T, ev)}

    lrs = {kind: v2b.best_lr(kind) for kind in ("mse", "pdal")}
    res["lr"] = {kind: {"best": lr, "sel": {str(k): v for k, v in sel.items()},
                        "best_epoch": {str(l_): int(load(OUT / v2b.job_name(kind, l_, 0) / "result.npz")["best_epoch"])
                                       for l_ in v2b.LRS},
                        "epochs_run": {str(l_): int(load(OUT / v2b.job_name(kind, l_, 0) / "result.npz")["epochs_run"])
                                       for l_ in v2b.LRS}}
                 for kind, (lr, sel) in lrs.items()}
    pdal_runs = [load(OUT / v2b.job_name("pdal", lrs["pdal"][0], s) / "result.npz") for s in (0, 1, 2)]
    mse_runs = [load(OUT / v2b.job_name("mse", lrs["mse"][0], s) / "result.npz") for s in (0, 1, 2)]
    res["lr"]["pdal"]["best_epochs_seeds"] = [int(r["best_epoch"]) for r in pdal_runs]
    res["lr"]["mse"]["best_epochs_seeds"] = [int(r["best_epoch"]) for r in mse_runs]

    fz = load(OUT / "frozen" / "result.npz")
    g_pdal = grid([neighbours(r["val_emb"], r["tr_emb"], TR) for r in pdal_runs], TR, VA, ev, base_rate)
    g_fz = grid([neighbours(fz["val_emb"], fz["tr_emb"], TR, normalize=True)], TR, VA, ev, base_rate)
    best_p, best_f = best_setting(g_pdal), best_setting(g_fz)
    res["grid"] = {name: {setting_name(s): {m: [r[m] for r in rows] for m in ("sel_mae", "mae", "brier", "auc")}
                          for s, rows in g.items()} for name, g in (("pdal", g_pdal), ("frozen", g_fz))}
    res["best_setting"] = {"pdal": setting_name(best_p), "frozen": setting_name(best_f)}

    B2 = load(V2 / "baselines" / "result.npz")
    sub = lambda r: {k: (None if r.get(k) is None else np.asarray(r[k])[ev]) for k in ("dI24", "p_ri", "I_t")}  # noqa
    arms = {"pdal": [sub(r["prods"]) for r in g_pdal[best_p]],
            "pdal_idw": [sub(r) for r in pdal_runs], "mse": [sub(r) for r in mse_runs],
            "frozen": [sub(r["prods"]) for r in g_fz[best_f]],
            "frozen_raw": [sub(load(V2 / "frozen" / "result.npz"))],
            "pdal_v2": [sub(load(V2 / f"pdal_l1_s{s}" / "result.npz")) for s in (0, 1, 2)],
            "mse_v2": [sub(load(V2 / f"mse_s{s}" / "result.npz")) for s in (0, 1, 2)],
            "trend": [{"dI24": B2["trend"][ev], "p_ri": (B2["trend"][ev] >= RI_KT).astype(float), "I_t": None}],
            "persistence": [{"dI24": B2["persistence"][ev], "p_ri": np.zeros(ev.sum()), "I_t": None}]}
    true_dI, true_I, storms, basin = VA["dI"][ev], VA["I"][ev], VA["storm"][ev], VA["basin"][ev]
    order = list(arms)
    res["main"] = arm_table(arms, storms, true_dI, true_I, base_rate)
    res["basin"] = {b: arm_table(arms, storms, true_dI, true_I, base_rate, sel=basin == b) for b in ("AL", "EP")}

    sc = res["seed_check"]
    lr_md = ["| Arm | " + " | ".join(f"lr {v2b.lr_tag(l_)}" for l_ in v2b.LRS) + " | chosen |", "|---|---|---|---|---|"]
    for kind in ("mse", "pdal"):
        d = res["lr"][kind]
        lr_md.append(f"| {kind.upper()} | " + " | ".join(
            f"{d['sel'][str(l_)]:.3f} (best ep {d['best_epoch'][str(l_)]} of {d['epochs_run'][str(l_)]})"
            for l_ in v2b.LRS) + f" | {v2b.lr_tag(d['best'])}; seeds' best epochs {d['best_epochs_seeds']} |")
    grid_md = []
    for name, g in (("pdal", g_pdal), ("frozen", g_fz)):
        grid_md += ["", f"{'PDAL tuned (mean of 3 seeds)' if name == 'pdal' else 'Frozen ImageNet, L2-normalized'}: "
                    "selection MAE (all filtered val) / eval ΔI24 MAE / Brier / ROC-AUC", "",
                    "| Weighting | " + " | ".join(f"k={k}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
        for w, t in [("idw", None)] + [("softmax", t) for t in TAUS]:
            cells = []
            for k in KS:
                rows = g[(k, w, t)]
                cells.append(" / ".join(f"{np.mean([r[m] for r in rows]):.{nd}f}" for m, nd in
                                        (("sel_mae", 2), ("mae", 2), ("brier", 4), ("auc", 3))))
            grid_md.append(f"| {'IDW' if w == 'idw' else f'softmax τ={t}'} | " + " | ".join(cells) + " |")
    md = ["# Version 2 follow-up tables", "",
          f"Seed check (V2 PDAL λ=1): eval MAE {sc['eval_mae']} (k {sc['k']}); at k=20 {sc['eval_mae_k20']}; "
          f"selection-set MAE {sc['sel_mae']}; prediction correlation between seeds {sc['pred_corr']}, mean |diff| "
          f"{sc['pred_mean_abs_diff']} kt; identical top-3 share {sc['top3_identical_share']}; forecast SD "
          f"{sc['pred_sd']} vs observed {sc['obs_sd']}; best epochs {sc['best_epoch']}.", "",
          "lr tuning (seed 0; best-epoch selection MAE, kt):", "", *lr_md, *grid_md, "",
          f"Chosen settings (lowest mean selection MAE): PDAL {setting_name(best_p)}, frozen {setting_name(best_f)}.", ""]
    md += main_table_md(res["main"], order, f"## Main table: {res['main']['n']} eval windows, {res['main']['n_storms']} "
                        f"storms, {res['main']['n_ri']} RI; [95% storm-bootstrap CI], ± seed std")
    for b in ("AL", "EP"):
        t = res["basin"][b]
        md += [""] + main_table_md(t, order, f"## {b}: {t['n']} windows, {t['n_storms']} storms, {t['n_ri']} RI")
    res["arm_e"] = arm_e_tables()
    md += ["", "## Arm E (Version 1 table)"] + arm_e_md(res["arm_e"])

    # bias at >= 113 kt with CIs (H2)
    md += ["", "## Bias at ≥113 kt (H2)"]
    a1 = load(V1 / "A_s0" / "result.npz")
    fix = a1["val_fix"].astype(bool)
    v1p = {"A": [load(V1 / f"A_s{s}" / "result.npz")["val_pred"][fix] for s in (0, 1, 2)],
           "B": [load(V1 / f"B_s{s}" / "result.npz")["val_pred"][fix] for s in (0, 1, 2)],
           "C": [load(V1 / "C" / "result.npz")["val_pred"][fix]]}
    for tag in ("E", "E_mse"):
        if (OUT / f"{tag}_s0" / "result.npz").exists():
            v1p[tag] = [load(OUT / f"{tag}_s{s}" / "result.npz")["val_pred"][fix] for s in (0, 1, 2)]
    kt1 = a1["val_kt"][fix]
    res["major"] = {"v1_nowcast": major_bias(v1p, kt1, a1["val_storms"][fix], "A", kt1 >= 113)}
    md += major_md("Version 1 nowcast bias at ≥113 kt", res["major"]["v1_nowcast"], "A")
    for key, field, truth, label in (("v2_nowcast", "I_t", true_I, "nowcast"), ("v2_dI24", "dI24", true_dI, "ΔI24")):
        res["major"][key] = major_bias({a: [r[field] for r in arms[a]] for a in ("pdal", "mse", "frozen")}, truth,
                                       storms, "pdal", true_I >= 113)
        md += major_md(f"Version 2 {label} bias at t ≥ 113 kt", res["major"][key], "pdal")
    (OUT / "results_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    json.dump(res, open(OUT / "results.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    print("\n".join(md))
    y = true_dI >= RI_KT
    curves_figure(arms, y)
    reliability_figure(arms, y, best_p)


if __name__ == "__main__":
    main()
