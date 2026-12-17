"""Paper figures and the validation numbers behind Tables 1-2 (frozen configuration; validation only).

The paper keeps 4 figures (John, 2026-11-12). Writes docs/paper/val_numbers.json and, in docs/paper/figures/:
  fig1_pipeline.png       method diagram
  fig2_gallery.png        copy of <exports>/pdal_v3/errors/gallery.png
  fig3_main_forest.png    dI24 MAE per arm and paired differences (frozen PDAL - arm), storm-bootstrap CIs
  (fig4_reliability.png   is written by tc_analogs.v3_calibration, the H3 analysis, not here)
Supplementary figures go to docs/results/figures/v3/:
  ri_roc_pr.png           RI ROC and precision-recall (frozen configuration; v2b_report.curves_figure)
  ablation.png            ablation paired differences (configuration - base)
  (per_storm.png and gallery.png are written there by tc_analogs.v3_errors)
The 2024-2025 test split is never read.
"""
from __future__ import annotations

import json
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from tc_analogs import v2, v2b, v3  # noqa: E402
from tc_analogs.paths import REPO_ROOT  # noqa: E402
from tc_analogs.v2_metrics import RI_KT  # noqa: E402
from tc_analogs.v2b_report import arm_table, load  # noqa: E402
from tc_analogs.v3_report import NAMES as V3_NAMES  # noqa: E402
from tc_analogs.v3_report import products  # noqa: E402

FIG = REPO_ROOT / "docs" / "paper" / "figures"
SUPP = REPO_ROOT / "docs" / "results" / "figures" / "v3"
TEXT, TEXT2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
BLUE, ORANGE, GREEN, GOLD, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
ARM_NAMES = {"pdal": "PDAL + kNN (ours)", "mse": "MSE regression + RI head", "frozen_raw": "Frozen ImageNet + kNN",
             "persistence": "Persistence", "trend": "12 h trend"}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6, axis="x")
    ax.set_axisbelow(True)


def pipeline():
    fig, ax = plt.subplots(figsize=(10, 2.6), facecolor=SURFACE)
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.6)
    boxes = [(0.1, "GOES band-13 IR\n3 frames: t−6 h, t−3 h, t\n224×224, 180–320 K"),
             (2.1, "ResNet-34\n(ImageNet init,\nfine-tuned)"),
             (4.0, "Head 512→256→256\nL2-normalized\nembedding"),
             (6.0, "kNN over train windows\nk = 50, one per storm\ninverse-distance weights"),
             (8.1, "ΔI24 (weighted mean)\nI_t nowcast\nP(RI) = weighted share\n≥ 30 kt; top-3 analogs")]
    for x, txt in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.95), 1.75, 1.3, boxstyle="round,pad=0.04,rounding_size=0.08",
                                    facecolor="#eef4fc", edgecolor=BLUE, linewidth=1.2))
        ax.text(x + 0.875, 1.6, txt, ha="center", va="center", fontsize=8, color=TEXT)
    for x0, x1 in ((1.85, 2.1), (3.85, 4.0), (5.75, 6.0), (7.75, 8.1)):
        ax.add_patch(FancyArrowPatch((x0, 1.6), (x1, 1.6), arrowstyle="-|>", mutation_scale=12, color=TEXT2))
    ax.text(4.875, 0.45, "Training: scale-invariant PDAL aligns pairwise embedding distances with pairwise distances of "
            "the label (z(I_t), λ·z(ΔI24)), λ = 1, over storm-capped batches of 128",
            ha="center", va="center", fontsize=8, color=TEXT2)
    fig.savefig(FIG / "fig1_pipeline.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def forest(rows, title, path, xlabel):
    """rows: (label, point, lo, hi, colour)."""
    fig, ax = plt.subplots(figsize=(6.2, 0.42 * len(rows) + 1.0), facecolor=SURFACE)
    style(ax)
    y = np.arange(len(rows))[::-1]
    for yy, (lab, p, lo, hi, col) in zip(y, rows):
        ax.plot([lo, hi], [yy, yy], color=col, linewidth=2, solid_capstyle="round")
        ax.plot(p, yy, "o", color=col, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.text(hi, yy + 0.22, f"{p:+.2f}", fontsize=7, color=TEXT2, ha="right")
    ax.axvline(0, color=TEXT2, linewidth=1, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8, color=TEXT)
    ax.set_xlabel(xlabel, fontsize=8, color=TEXT2)
    ax.set_title(title, fontsize=9, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    FIG.mkdir(parents=True, exist_ok=True)
    T = np.load(v2.OUT / "tables.npz", allow_pickle=False)
    TR = {k[3:]: T[k] for k in T.files if k.startswith("tr_")}
    VA = {k[3:]: T[k] for k in T.files if k.startswith("va_")}
    ev = VA["eval"].astype(bool)
    base_rate = float((TR["dI"] >= RI_KT).mean())
    sub = lambda r: {k: (None if r.get(k) is None else np.asarray(r[k])[ev]) for k in ("dI24", "p_ri", "I_t")}  # noqa
    B2 = load(v2.OUT / "baselines" / "result.npz")
    arms = {"pdal": [sub(products(load(v3.run_dir("base", s) / "result.npz"), TR)) for s in v3.SEEDS],
            "mse": [sub(load(v2b.OUT / v2b.job_name("mse", 3e-4, s) / "result.npz")) for s in v3.SEEDS],
            "frozen_raw": [sub(load(v2.OUT / "frozen" / "result.npz"))],
            "persistence": [{"dI24": B2["persistence"][ev], "p_ri": np.zeros(ev.sum()), "I_t": None}],
            "trend": [{"dI24": B2["trend"][ev], "p_ri": (B2["trend"][ev] >= RI_KT).astype(float), "I_t": None}]}
    tab = arm_table(arms, VA["storm"][ev], VA["dI"][ev], VA["I"][ev], base_rate,
                    diffs=("mse", "frozen_raw", "persistence", "trend"))
    json.dump({"table1": tab, "ablation": json.load(open(v3.OUT / "results.json"))["ablation"],
               "ofcl": json.load(open(v3.OUT / "results.json"))["ofcl"]},
              open(REPO_ROOT / "docs" / "paper" / "val_numbers.json", "w"), indent=1,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))

    pipeline()
    cols = {"mse": ORANGE, "frozen_raw": GREEN, "persistence": PURPLE, "trend": GOLD}
    rows = []
    for k, d in tab["diff_ci"].items():
        a = k.split("-", 1)[1]
        rows.append((f"PDAL − {ARM_NAMES[a]}", tab["point"]["pdal"]["dI_mae"][0] - tab["point"][a]["dI_mae"][0],
                     d["dI_mae"][0], d["dI_mae"][1], cols[a]))
    forest(rows, "ΔI24 MAE difference, frozen PDAL − baseline (2023 validation, 568 windows) [VAL]",
           FIG / "fig3_main_forest.png", "kt (negative: PDAL better); 95% storm-bootstrap CI")
    ab = json.load(open(v3.OUT / "results.json"))["ablation"]
    rows = []
    for k, d in ab["diff_ci"].items():
        a = k.split("-", 1)[1]
        p = ab["point"][a]["dI_mae"][0] - ab["point"]["pdal"]["dI_mae"][0]
        rows.append((V3_NAMES[a], p, -d["dI_mae"][1], -d["dI_mae"][0], BLUE))
    forest(rows, "Ablations: ΔI24 MAE, configuration − frozen base (3 seeds each) [VAL]", SUPP / "ablation.png",
           "kt (positive: worse than the base); 95% storm-bootstrap CI")
    # supplementary RI ROC / PR curves: the follow-up's plot, redrawn for the frozen configuration
    from tc_analogs import v2b_report as R

    old = (R.OUT, dict(R.NAMES))
    try:
        R.OUT = SUPP
        R.NAMES.update(pdal="PDAL + kNN (ours, k = 50 IDW)", mse="MSE regression + RI head",
                       frozen="Frozen ImageNet + kNN")
        curve_arms = {"pdal": arms["pdal"], "mse": arms["mse"], "frozen": arms["frozen_raw"], "trend": arms["trend"]}
        R.curves_figure(curve_arms, VA["dI"][ev] >= RI_KT)
    finally:
        R.OUT, R.NAMES = old[0], old[1]
    (SUPP / "roc_pr_ri.png").replace(SUPP / "ri_roc_pr.png")
    shutil.copy(v3.OUT / "errors" / "gallery.png", FIG / "fig2_gallery.png")
    print({a: tab["point"][a]["dI_mae"] for a in arms})
    print({k: v["dI_mae"] for k, v in tab["diff_ci"].items()})


if __name__ == "__main__":
    main()
