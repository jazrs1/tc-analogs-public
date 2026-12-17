"""H3 on validation: is the analog RI fraction a calibrated RI probability? (No training; the test split is never read.)

H3 (John, 2026-11-12): "the fraction of analogs that underwent RI is a calibrated RI probability."
Evaluated on the 568 eval-eligible 2023 validation windows (40 RI) for the frozen configuration:
  pdal             the frozen product: inverse-distance-weighted share of the k = 50 analogs with dI24 >= 30 kt
  pdal_unweighted  sensitivity: the plain fraction of the same 50 analogs
  mse              the tuned MSE network's RI head (sigmoid), the learned non-analog reference
  frozen_raw       untrained ImageNet features + kNN (k = 20, IDW), the analog reference without PDAL
Per run: Brier score and its Murphy decomposition (10 equal-width bins; uncertainty from the sample RI rate; the
binning residual is reported), ECE (10 equal-width bins; 10 equal-count bins as a sensitivity), mean forecast
against observed rate, and where the forecasts lie. Seeds are averaged; brackets are 95% storm-bootstrap CIs
(1,000 resamples, seed 0) of the seed mean, with paired differences. A calibrated-forecaster null (outcomes redrawn
as Bernoulli(p), independent windows) gives the ECE expected from sampling alone; within-storm correlation makes
the true spread wider, so its tail probability overstates the evidence against calibration.

Writes <exports>/pdal_v3/calibration/{results.json, calibration.md} and docs/paper/figures/fig4_reliability.png.
"""
from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tc_analogs import calibration as C  # noqa: E402
from tc_analogs import v2, v2b, v3  # noqa: E402
from tc_analogs import v2b_metrics as M  # noqa: E402
from tc_analogs.paths import REPO_ROOT  # noqa: E402
from tc_analogs.v2_metrics import RI_KT  # noqa: E402
from tc_analogs.v2b_report import load, neighbours  # noqa: E402

OUT = v3.OUT / "calibration"
FIG = REPO_ROOT / "docs" / "paper" / "figures" / "fig4_reliability.png"
B = 1000
MIN_DRAWN = 5  # reliability points from fewer windows per run are not drawn (counts still shown below)
NAMES = {"pdal": "PDAL + kNN (ours; IDW share, k = 50)", "pdal_unweighted": "PDAL + kNN, unweighted fraction",
         "mse": "MSE regression + RI head", "frozen_raw": "Frozen ImageNet + kNN"}
COLORS = {"pdal": "#2a78d6", "mse": "#eb6834", "frozen_raw": "#1baf7a"}
TEXT, TEXT2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"


def run_stats(p, y, n_null=1000):
    d = C.brier_decomposition(p, y)
    null = C.calibrated_null(p, n=n_null, seed=0)
    e = C.ece(p, y)
    return {**d, "ece": e, "ece_count": C.ece(p, y, strategy="count"),
            "ece_null_mean": float(null["ece"].mean()), "ece_null_p95": float(np.percentile(null["ece"], 95)),
            "ece_null_tail": float((null["ece"] >= e).mean()),
            "rel_null_p95": float(np.percentile(null["reliability"], 95)),
            "frac_gt_0.3": float((p > 0.3).mean()), "frac_gt_0.5": float((p > 0.5).mean()), "max_p": float(p.max())}


def boot_stats(p, y):
    d = C.brier_decomposition(p, y)
    return {"ece": C.ece(p, y), "reliability": d["reliability"], "resolution": d["resolution"],
            "brier": d["brier"], "mean_p_minus_obs": d["mean_p"] - d["obs_rate"]}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(parents=True, exist_ok=True)
    T = np.load(v2.OUT / "tables.npz", allow_pickle=False)
    TR = {k[3:]: T[k] for k in T.files if k.startswith("tr_")}
    VA = {k[3:]: T[k] for k in T.files if k.startswith("va_")}
    ev = VA["eval"].astype(bool)
    y = (VA["dI"][ev] >= RI_KT).astype(float)
    storms = VA["storm"][ev]
    arms = {"pdal": [], "pdal_unweighted": [], "mse": [], "frozen_raw": []}
    for s in v3.SEEDS:
        run = load(v3.run_dir("base", s) / "result.npz")
        idx, dist = neighbours(run["val_emb"], run["tr_emb"], TR)
        arms["pdal"].append(M.weighted_products(idx, dist, TR["I"], TR["dI"], v3.K_REPORT, "idw")["p_ri"][ev])
        arms["pdal_unweighted"].append((TR["dI"][np.asarray(idx)[:, :v3.K_REPORT]] >= RI_KT).mean(1)[ev])
        arms["mse"].append(load(v2b.OUT / v2b.job_name("mse", 3e-4, s) / "result.npz")["p_ri"][ev])
    arms["frozen_raw"].append(load(v2.OUT / "frozen" / "result.npz")["p_ri"][ev])

    res = {"n": int(ev.sum()), "n_ri": int(y.sum()), "n_storms": int(len(set(storms))),
           "train_ri_rate": float((TR["dI"] >= RI_KT).mean()), "arms": {}}
    for a, runs in arms.items():
        per = [run_stats(p, y) for p in runs]
        res["arms"][a] = {"per_seed": per,
                          "mean": {m: float(np.mean([r[m] for r in per])) for m in per[0]},
                          "std": {m: float(np.std([r[m] for r in per])) for m in per[0]}}
    boots = M.storm_bootstrap(storms, n=B, seed=0)
    samp = {a: [] for a in arms}
    for b in boots:
        for a, runs in arms.items():
            st = [boot_stats(p[b], y[b]) for p in runs]
            samp[a].append({m: float(np.mean([s[m] for s in st])) for m in st[0]})
    keys = list(samp["pdal"][0])
    for a in arms:
        res["arms"][a]["ci"] = {m: M.ci([s[m] for s in samp[a]]) for m in keys}
    res["diff_ci"] = {f"pdal-{a}": {m: M.ci([sp[m] - sa[m] for sp, sa in zip(samp["pdal"], samp[a])]) for m in keys}
                      for a in ("pdal_unweighted", "mse", "frozen_raw")}
    # reliability-diagram points (seeds pooled) and a calibrated band for PDAL: one outcome draw per window from
    # Bernoulli(seed-mean p), shared by the three seeds' forecasts, as the real outcomes are
    diag = {}
    for a in ("pdal", "mse", "frozen_raw"):
        P = np.concatenate(arms[a])
        n, mp, of = C.bin_stats(P, np.tile(y, len(arms[a])))
        diag[a] = {"n_per_run": (n / len(arms[a])).tolist(), "mean_p": mp.tolist(), "obs": of.tolist()}
    rng = np.random.default_rng(0)
    pbar = np.mean(arms["pdal"], axis=0)
    P = np.concatenate(arms["pdal"])
    band = []
    for _ in range(2000):
        ys = (rng.random(pbar.shape) < pbar).astype(float)
        band.append(C.bin_stats(P, np.tile(ys, len(arms["pdal"])))[2])
    band = np.array(band)
    with np.errstate(invalid="ignore"):
        diag["pdal"]["band"] = [np.nanpercentile(band[:, j], [5, 95]).tolist() if np.isfinite(band[:, j]).any()
                                else [np.nan, np.nan] for j in range(band.shape[1])]
    res["diagram"] = diag
    json.dump(res, open(OUT / "results.json", "w"), indent=1)
    figure(res)
    (OUT / "calibration.md").write_text(markdown(res), encoding="utf-8")
    print(markdown(res))


def figure(res):
    d = res["diagram"]
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(4.6, 5.4), height_ratios=(3, 1.1), sharex=True, facecolor=SURFACE)
    for a_ in (ax, axh):
        a_.set_facecolor(SURFACE)
        for s in ("top", "right"):
            a_.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a_.spines[s].set_color(TEXT2)
        a_.tick_params(colors=TEXT2, labelsize=8)
        a_.grid(color=GRID, linewidth=0.6)
        a_.set_axisbelow(True)
    ax.plot([0, 1], [0, 1], color=TEXT2, linestyle="--", linewidth=1)
    mp = np.array(d["pdal"]["mean_p"], float)
    band = np.array(d["pdal"]["band"], float)
    ok = np.isfinite(mp) & np.isfinite(band[:, 0]) & (np.array(d["pdal"]["n_per_run"]) >= MIN_DRAWN)
    for x, (lo, hi) in zip(mp[ok], band[ok]):
        ax.plot([x, x], [lo, hi], color=COLORS["pdal"], alpha=0.35, linewidth=6, solid_capstyle="butt")
    edges = np.linspace(0, 1, 11)
    for i, a in enumerate(("pdal", "mse", "frozen_raw")):
        m = res["arms"][a]["mean"]
        x, o = np.array(d[a]["mean_p"], float), np.array(d[a]["obs"], float)
        sparse = np.array(d[a]["n_per_run"]) < MIN_DRAWN
        x[sparse], o[sparse] = np.nan, np.nan
        ax.plot(x, o, marker="o", markersize=5 if a == "pdal" else 4, linewidth=2 if a == "pdal" else 1.4,
                color=COLORS[a], markeredgecolor=SURFACE, markeredgewidth=1,
                label=f"{NAMES[a].split(' (')[0]}  ECE {m['ece']:.3f}")
        axh.bar(edges[:-1] + 0.006 + i * 0.03, d[a]["n_per_run"], 0.027, color=COLORS[a], align="edge")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Observed RI frequency", fontsize=8, color=TEXT2)
    ax.set_title("RI reliability, 2023 validation (568 windows, 40 RI) [VAL]", fontsize=8.5, color=TEXT)
    ax.legend(fontsize=7, frameon=False, labelcolor=TEXT, loc="upper left")
    ax.text(0.98, 0.04, "shaded: 5–95% range for a calibrated\nforecaster (PDAL, independent windows);\n"
            f"bins with < {MIN_DRAWN} windows per run not drawn",
            fontsize=6.5, color=TEXT2, ha="right", va="bottom", transform=ax.transAxes)
    axh.set_yscale("log")
    axh.set_xlabel("Forecast RI probability (10 bins)", fontsize=8, color=TEXT2)
    axh.set_ylabel("Windows", fontsize=8, color=TEXT2)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=200)
    plt.close(fig)


def markdown(res):
    A = res["arms"]

    def c(a, m, nd=3):
        lo, hi, _ = A[a]["ci"][m]
        return f"[{lo:.{nd}f}, {hi:.{nd}f}]"

    def dc(k, m, nd=3):
        lo, hi, _ = res["diff_ci"][k][m]
        return f"[{lo:+.{nd}f}, {hi:+.{nd}f}]"

    lines = [f"Windows: {res['n']} ({res['n_storms']} storms, {res['n_ri']} RI, observed rate "
             f"{res['n_ri'] / res['n']:.3f}; training RI rate {res['train_ri_rate']:.3f}).", "",
             "| Arm | Brier | Reliability | Resolution | Uncertainty | Residual | ECE (width) | ECE (count) | "
             "ECE, calibrated null mean / 95th pct | Null tail P | Mean p | Share p > 0.3 / > 0.5 | Max p |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in A:
        m, s = A[a]["mean"], A[a]["std"]
        lines.append(
            f"| {NAMES[a]} | {m['brier']:.4f} {c(a, 'brier', 4)} | {m['reliability']:.4f} {c(a, 'reliability', 4)} | "
            f"{m['resolution']:.4f} {c(a, 'resolution', 4)} | {m['uncertainty']:.4f} | {m['residual']:+.4f} | "
            f"{m['ece']:.3f} ± {s['ece']:.3f} {c(a, 'ece')} | {m['ece_count']:.3f} | "
            f"{m['ece_null_mean']:.3f} / {m['ece_null_p95']:.3f} | {m['ece_null_tail']:.2f} | "
            f"{m['mean_p']:.3f} | {m['frac_gt_0.3']:.3f} / {m['frac_gt_0.5']:.3f} | {m['max_p']:.2f} |")
    lines += ["", "Paired differences, PDAL − arm (negative ECE / reliability, positive resolution: PDAL better):", "",
              "| Arm | ECE | Reliability | Resolution | Brier | Mean p − observed |", "|---|---|---|---|---|---|"]
    for k in res["diff_ci"]:
        lines.append(f"| {NAMES[k.split('-', 1)[1]]} | {dc(k, 'ece')} | {dc(k, 'reliability', 4)} | "
                     f"{dc(k, 'resolution', 4)} | {dc(k, 'brier', 4)} | {dc(k, 'mean_p_minus_obs')} |")
    d = res["diagram"]["pdal"]
    lines += ["", "PDAL reliability diagram (seeds pooled; band = 5–95% under calibration):", "",
              "| Bin | Windows per run | Mean p | Observed | Calibrated band |", "|---|---|---|---|---|"]
    for j in range(10):
        if d["n_per_run"][j] > 0:
            lo, hi = d["band"][j]
            lines.append(f"| {j / 10:.1f}–{(j + 1) / 10:.1f} | {d['n_per_run'][j]:.1f} | {d['mean_p'][j]:.3f} | "
                         f"{d['obs'][j]:.3f} | [{lo:.3f}, {hi:.3f}] |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
