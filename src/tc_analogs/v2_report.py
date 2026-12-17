"""Version 2 report: tables (markdown), results.json and figures under <exports>/pdal_v2/.

Evaluation set: validation windows whose anchor t and t+24 h are both best-track fixes (eval-eligible). Seeds are
averaged (mean +- std) for PDAL lam=1 and MSE; the other arms have one run. The RI reference rate for the Brier
skill score is the train-split share of windows with dI24 >= 30 kt (all filtered train windows).
"""
from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tc_analogs.analog import CATEGORIES, metrics  # noqa: E402
from tc_analogs.paths import CONFIGS, PATHS  # noqa: E402
from tc_analogs.v2 import OUT  # noqa: E402
from tc_analogs.v2_metrics import RI_KT, delta_metrics, ri_metrics  # noqa: E402

COLORS = {"pdal": "#2a78d6", "mse": "#eb6834", "frozen": "#1baf7a", "trend": "#eda100", "persistence": "#6250d6"}
NAMES = {"pdal": "PDAL λ=1 + kNN", "mse": "MSE regression + RI head", "frozen": "Frozen ImageNet + kNN",
         "trend": "12 h trend", "persistence": "Persistence", "pdal_l0.5": "PDAL λ=0.5 + kNN",
         "pdal_l2": "PDAL λ=2 + kNN"}
TEXT, TEXT2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
GROUPS = ("all", *CATEGORIES, "intensifying", "steady", "weakening", "AL", "EP")


def load(name):
    z = np.load(OUT / name / "result.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def ms(values):
    v = np.asarray(values, float)
    if np.isnan(v).all():  # an empty group (e.g. no TD windows): shown as "–"
        return (float("nan"), 0.0)
    return (float(np.nanmean(v)), float(np.nanstd(v)) if len(v) > 1 else 0.0)


def fmt(t, sign=False, nd=1):
    m, s = t
    if np.isnan(m):
        return "–"
    f = f"{m:+.{nd}f}" if sign else f"{m:.{nd}f}"
    return f"{f} ± {s:.{nd}f}" if s else f


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # tables hold ≥, λ, ± (cp1252 consoles)
    T = np.load(OUT / "tables.npz", allow_pickle=False)
    ev = T["va_eval"]
    true_dI, true_I, basin = T["va_dI"][ev], T["va_I"][ev], T["va_basin"][ev]
    base_rate = float((T["tr_dI"] >= RI_KT).mean())
    runs = {"pdal": [load(f"pdal_l1_s{s}") for s in (0, 1, 2)], "mse": [load(f"mse_s{s}") for s in (0, 1, 2)],
            "frozen": [load("frozen")], "pdal_l0.5": [load("pdal_l0.5_s0")], "pdal_l2": [load("pdal_l2_s0")]}
    B = load("baselines")
    preds = {a: [r["dI24"][ev] for r in rs] for a, rs in runs.items()}
    preds["persistence"], preds["trend"] = [B["persistence"][ev]], [B["trend"][ev]]
    ri = {a: [r["p_ri"][ev] for r in rs] for a, rs in runs.items()}
    ri["persistence"] = [np.zeros(ev.sum())]               # persistence never forecasts RI
    ri["trend"] = [(B["trend"][ev] >= RI_KT).astype(float)]  # deterministic: 1 if the trend reaches 30 kt
    nowcast = {a: [r["I_t"][ev] for r in rs] for a, rs in runs.items()}

    dm = {a: [delta_metrics(p, true_dI, true_I, basin) for p in ps] for a, ps in preds.items()}
    rim = {a: [ri_metrics(p, true_dI, base_rate) for p in ps] for a, ps in ri.items()}
    nm = {a: [metrics(p, true_I) for p in ps] for a, ps in nowcast.items()}
    nm_major = {a: [metrics(p[true_I >= 113], true_I[true_I >= 113]) for p in ps] for a, ps in nowcast.items()}

    def agg(d, key, m):
        return ms([x[key][m] for x in d])

    major = true_I >= 113
    major_dI_bias = {a: ms([metrics(p[major], true_dI[major])["bias"] for p in ps]) for a, ps in preds.items()}

    # lambda and k selection: validation dI24 MAE on all filtered validation windows (the selection set)
    sel = {name: float(np.abs(load(name)["dI24"] - T["va_dI"]).mean())
           for name in ("pdal_l0.5_s0", "pdal_l1_s0", "pdal_l2_s0")}
    best_lam = min(sel, key=sel.get)
    ks = {a: [int(r["k"]) for r in rs] for a, rs in runs.items() if "k" in rs[0]}

    arms = ["pdal", "mse", "frozen", "trend", "persistence", "pdal_l0.5", "pdal_l2"]
    n_ri = int((true_dI >= RI_KT).sum())
    md = [f"Validation 2023, eval-eligible windows (t and t+24 h at best-track fixes): {int(ev.sum())} windows, "
          f"{len(set(T['va_storm'][ev]))} storms, {n_ri} RI (dI24 >= 30 kt). Train RI rate (BSS reference): "
          f"{base_rate:.3f}.", "",
          "| Arm | dI24 MAE | dI24 RMSE | dI24 bias | Nowcast MAE | Brier | BSS | Hit rate @50% | FAR @50% | POFD @50% |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        now = fmt(ms([x["mae"] for x in nm[a]])) if a in nm else "–"
        md.append(f"| {NAMES[a]} | {fmt(agg(dm[a], 'all', 'mae'))} | {fmt(agg(dm[a], 'all', 'rmse'))} | "
                  f"{fmt(agg(dm[a], 'all', 'bias'), True)} | {now} | {fmt(ms([x['brier'] for x in rim[a]]), nd=3)} | "
                  f"{fmt(ms([x['bss'] for x in rim[a]]), True, 3)} | {fmt(ms([x['hit_rate'] for x in rim[a]]), nd=2)} | "
                  f"{fmt(ms([x['false_alarm_ratio'] for x in rim[a]]), nd=2)} | "
                  f"{fmt(ms([x['false_alarm_rate'] for x in rim[a]]), nd=3)} |")
    for metric in ("mae", "bias"):
        md += ["", f"dI24 {metric.upper()} by group (kt; n per group from the first arm):", "",
               "| Arm | " + " | ".join(f"{g} (n={dm['pdal'][0][g]['n']})" for g in GROUPS[1:]) + " |",
               "|---|" + "---|" * (len(GROUPS) - 1)]
        for a in arms[:5]:
            md.append(f"| {NAMES[a]} | " + " | ".join(fmt(agg(dm[a], g, metric), metric == "bias") for g in GROUPS[1:]) + " |")
    md += ["", f"Nowcast at t >= 113 kt (n={int((true_I >= 113).sum())}): bias "
           + ", ".join(f"{NAMES[a]} {fmt(ms([x['bias'] for x in nm_major[a]]), True)}" for a in ("pdal", "mse", "frozen"))
           + "; dI24 bias at t >= 113 kt: "
           + ", ".join(f"{NAMES[a]} {fmt(major_dI_bias[a], True)}" for a in ("pdal", "mse", "frozen", "trend")),
           f"λ selection (val dI24 MAE, all filtered windows, seed 0): {json.dumps({k: round(v, 3) for k, v in sel.items()})}"
           f" -> best {best_lam}. Chosen k: {json.dumps(ks)}.",
           "Training time (min): " + json.dumps({a: [round(float(r['train_s']) / 60, 1) for r in rs]
                                                 for a, rs in runs.items()}),
           f"Trend fell back to persistence (t-12 h before the HURDAT2 track) for "
           f"{int(B['trend_fallback'][ev].sum())} eval windows."]
    (OUT / "results_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    json.dump({"delta": dm, "ri": rim, "nowcast": nm, "nowcast_major": nm_major, "base_rate": base_rate,
               "lambda_selection": sel, "best_lambda": best_lam, "k": ks}, open(OUT / "results.json", "w"),
              indent=1, default=float)
    print("\n".join(md))
    reliability_figure(ri, true_dI)
    example_figure(T, runs["pdal"][0], ev)


def reliability_figure(ri, true_dI):
    o = (true_dI >= RI_KT).astype(float)
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(5.5, 6.5), height_ratios=(3, 1), sharex=True, facecolor=SURFACE)
    style(ax)
    style(axh)
    ax.plot([0, 1], [0, 1], color=TEXT2, linestyle="--", linewidth=1)
    edges = np.linspace(0, 1, 11)
    for i, a in enumerate(("pdal", "mse", "frozen")):
        p = np.concatenate(ri[a])  # all seeds pooled
        oo = np.tile(o, len(ri[a]))
        b = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
        mp = [p[b == j].mean() if (b == j).any() else np.nan for j in range(10)]
        of = [oo[b == j].mean() if (b == j).any() else np.nan for j in range(10)]
        ax.plot(mp, of, marker="o", markersize=5, linewidth=2, color=COLORS[a], label=NAMES[a])
        axh.bar(edges[:-1] + 0.005 + i * 0.031, np.bincount(b, minlength=10) / len(ri[a]), 0.028,
                color=COLORS[a], align="edge")
    ax.set_ylabel("Observed RI frequency", fontsize=8, color=TEXT2)
    ax.set_title("RI reliability (validation 2023, eval-eligible windows, seeds pooled)", fontsize=9, color=TEXT)
    ax.legend(fontsize=8, frameon=False, labelcolor=TEXT)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    axh.set_xlabel("Forecast RI probability (10 bins)", fontsize=8, color=TEXT2)
    axh.set_ylabel("Windows per run", fontsize=8, color=TEXT2)
    axh.set_yscale("log")
    fig.tight_layout()
    fig.savefig(OUT / "reliability_ri.png", dpi=150)
    plt.close(fig)


def example_figure(T, run, ev):
    """The eval-eligible validation window with the largest observed dI24, beside its top-3 analogs (frame at t)."""
    names = pd.read_csv(CONFIGS / "analog_storms.csv").set_index("atcf_id")["name"].to_dict()
    i = int(np.flatnonzero(ev)[np.argmax(T["va_dI"][ev])])
    panels = [("Query", T["va_storm"][i], T["va_time"][i], T["va_dI"][i], None)]
    for r, j in enumerate(run["top3"][i]):
        panels.append((f"Analog {r + 1}", T["tr_storm"][j], T["tr_time"][j], T["tr_dI"][j], T["tr_I"][j]))
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), facecolor=SURFACE)
    for ax, (title, storm, t, dI, I) in zip(axes, panels):
        df = pd.read_csv(PATHS.storm_windows / f"{storm}.csv")
        hits = np.flatnonzero(df["time"].to_numpy() == t)
        if not len(hits):
            raise ValueError(f"example figure: {storm} has no frame at {t} in {PATHS.storm_windows}")
        row = int(hits[0])
        img = np.load(PATHS.storm_windows / f"{storm}.npy", mmap_mode="r")[row]
        ax.imshow(np.clip((np.array(img) - 180) / 140, 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_axis_off()
        kt = df["intensity_kt"].iloc[row]
        ax.set_title(f"{title}: {names.get(storm, storm).title()} ({storm})\n{t[:13].replace('T', ' ')}Z, "
                     f"{kt:.0f} kt, ΔI24 {dI:+.0f} kt", fontsize=9, color=TEXT)
    fig.suptitle(f"Forecast ΔI24 {run['dI24'][i]:+.0f} kt, P(RI) {run['p_ri'][i]:.2f} (PDAL λ=1 seed 0, k={int(run['k'])})"
                 f"; observed ΔI24 {T['va_dI'][i]:+.0f} kt. Frames at t; cold = dark.", fontsize=9, color=TEXT2)
    fig.tight_layout()
    fig.savefig(OUT / "example_analogs.png", dpi=150)
    plt.close(fig)
