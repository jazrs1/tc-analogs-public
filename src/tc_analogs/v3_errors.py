"""Error analysis of the frozen PDAL configuration against tuned MSE on the validation eval windows (no training;
saved embeddings and predictions only). The 2024-2025 test split is never read.

PDAL: the frozen configuration (pdal_v2b/pdal_lr1e-4_s{0,1,2}, k = 50 inverse-distance retrieval); MSE: the tuned
regression (pdal_v2b/mse_lr3e-4_s{0,1,2}). Per-window errors are averaged over the 3 seeds' metrics (seed-mean MAE).

Outputs under <exports>/pdal_v3/errors/: per_storm.csv, situations.csv, errors.md, gallery.png, per_storm.png.

Definitions:
- tendency from the observed dI24: intensifying > +5 kt, weakening < -5 kt, otherwise steady.
- near land: any land (global-land-mask) within 200 km of the best-track centre at t, tested on rings at
  25, 50, ..., 200 km and 32 bearings; otherwise open ocean. (The windows themselves are already over water at t
  and t+24 h.)
- storm age: hours since the storm's first best-track fix (configs/analog_storms.csv first_fix); first 48 h vs later.
- peak intensity: the maximum best-track intensity in the storm's window CSV (its imaged lifetime).
"""
from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tc_analogs import v1, v2, v2b, v3  # noqa: E402
from tc_analogs import v2b_metrics as M  # noqa: E402
from tc_analogs.paths import CONFIGS, PATHS  # noqa: E402
from tc_analogs.v2_metrics import RI_KT, tendency  # noqa: E402
from tc_analogs.v2b_report import load  # noqa: E402
from tc_analogs.v3_report import products  # noqa: E402

OUT = v3.OUT / "errors"
COLORS = {"pdal": "#2a78d6", "mse": "#eb6834"}
TEXT, TEXT2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
LAND_KM, AGE_H = 200.0, 48.0


def near_land(lat, lon, radius_km=LAND_KM):
    from global_land_mask import globe

    rings = np.arange(25.0, radius_km + 1, 25.0)
    bearings = np.deg2rad(np.arange(0, 360, 360 / 32))
    out = np.zeros(len(lat), bool)
    for r in rings:
        dlat = (r / 111.2) * np.cos(bearings)[None, :]
        dlon = (r / 111.2) * np.sin(bearings)[None, :] / np.cos(np.deg2rad(np.asarray(lat)))[:, None]
        la = np.clip(np.asarray(lat)[:, None] + dlat, -89.9, 89.9)
        lo = ((np.asarray(lon)[:, None] + dlon + 180) % 360) - 180
        out |= globe.is_land(la, lo).any(1)
    v1.release_land_mask()
    return out


def window_meta(storms, times):
    """lat, lon at t (from the window CSVs) and storm age in hours."""
    first = pd.read_csv(CONFIGS / "analog_storms.csv").set_index("atcf_id")["first_fix"]
    lat, lon, age, peak = (np.full(len(storms), np.nan) for _ in range(4))
    for s in np.unique(storms):
        df = pd.read_csv(PATHS.storm_windows / f"{s}.csv").set_index("time")
        m = np.flatnonzero(storms == s)
        lat[m], lon[m] = df.loc[times[m], "lat"].to_numpy(float), df.loc[times[m], "lon"].to_numpy(float)
        t0 = pd.Timestamp(str(first[s]).replace("Z", ""), tz="UTC")
        age[m] = (pd.to_datetime(pd.Series(times[m]), utc=True) - t0).dt.total_seconds().to_numpy() / 3600
        peak[m] = df["intensity_kt"].max()
    return lat, lon, age, peak


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(parents=True, exist_ok=True)
    T = np.load(v2.OUT / "tables.npz", allow_pickle=False)
    TR = {k[3:]: T[k] for k in T.files if k.startswith("tr_")}
    VA = {k[3:]: T[k] for k in T.files if k.startswith("va_")}
    ev = VA["eval"].astype(bool)
    storms, times, I, dI, basin = VA["storm"][ev], VA["time"][ev], VA["I"][ev], VA["dI"][ev], VA["basin"][ev]
    pd_prods = [products(load(v3.run_dir("base", s) / "result.npz"), TR) for s in v3.SEEDS]
    P = np.stack([p["dI24"][ev] for p in pd_prods])          # [seed, window]
    Q = np.stack([load(v2b.OUT / v2b.job_name("mse", 3e-4, s) / "result.npz")["dI24"][ev] for s in v3.SEEDS])
    eP, eQ = np.abs(P - dI).mean(0), np.abs(Q - dI).mean(0)  # seed-mean absolute error per window
    names = pd.read_csv(CONFIGS / "analog_storms.csv").set_index("atcf_id")["name"].to_dict()
    lat, lon, age, peak = window_meta(storms, times)
    land = near_land(lat, lon)

    # per storm
    rows = []
    for s in np.unique(storms):
        m = storms == s
        rows.append({"storm": s, "name": names.get(s, s).title(), "basin": s[:2], "peak_kt": peak[m][0],
                     "n": int(m.sum()), "n_ri": int((dI[m] >= RI_KT).sum()), "pdal_mae": eP[m].mean(),
                     "mse_mae": eQ[m].mean(), "persistence_mae": np.abs(dI[m]).mean()})
    ps = pd.DataFrame(rows)
    ps["pdal_minus_mse"] = ps["pdal_mae"] - ps["mse_mae"]
    ps = ps.sort_values("pdal_minus_mse").reset_index(drop=True)
    ps.round(2).to_csv(OUT / "per_storm.csv", index=False)

    # situations
    ten = tendency(dI)
    groups = {"all": np.ones(len(dI), bool),
              **{f"tendency: {t}": ten == t for t in ("intensifying", "steady", "weakening")},
              f"open ocean (no land within {LAND_KM:.0f} km)": ~land, f"near land (within {LAND_KM:.0f} km)": land,
              f"storm age < {AGE_H:.0f} h": age < AGE_H, f"storm age >= {AGE_H:.0f} h": age >= AGE_H,
              "basin: AL": basin == "AL", "basin: EP": basin == "EP"}
    srows = []
    for g, m in groups.items():
        ix = np.flatnonzero(m)
        boots = M.storm_bootstrap(storms[ix], n=1000, seed=0)
        d = [eP[ix][b].mean() - eQ[ix][b].mean() for b in boots]
        lo, hi, _ = M.ci(d)
        srows.append({"group": g, "n": len(ix), "storms": len(set(storms[ix])), "n_ri": int((dI[ix] >= RI_KT).sum()),
                      "pdal_mae": eP[ix].mean(), "mse_mae": eQ[ix].mean(), "persistence_mae": np.abs(dI[ix]).mean(),
                      "pdal_bias": float((P[:, ix] - dI[ix]).mean()), "mse_bias": float((Q[:, ix] - dI[ix]).mean()),
                      "pdal_minus_mse": eP[ix].mean() - eQ[ix].mean(), "ci_lo": lo, "ci_hi": hi})
    sit = pd.DataFrame(srows)
    sit.round(2).to_csv(OUT / "situations.csv", index=False)

    md = ["# Error analysis (validation eval windows; frozen PDAL vs tuned MSE; seed-mean errors)", "",
          "## Per storm, sorted by PDAL − MSE ΔI24 MAE (kt)", "",
          "| Storm | Basin | Peak (kt) | Windows | RI | PDAL MAE | MSE MAE | Persistence MAE | PDAL − MSE |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in ps.itertuples():
        md.append(f"| {r.name} ({r.storm}) | {r.basin} | {r.peak_kt:.0f} | {r.n} | {r.n_ri} | {r.pdal_mae:.1f} | "
                  f"{r.mse_mae:.1f} | {r.persistence_mae:.1f} | {r.pdal_minus_mse:+.1f} |")
    md += ["", "## By situation (PDAL − MSE with 95% storm-bootstrap CI)", "",
           "| Group | Windows | Storms | RI | PDAL MAE | MSE MAE | Persistence MAE | PDAL bias | MSE bias | PDAL − MSE |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sit.itertuples():
        md.append(f"| {r.group} | {r.n} | {r.storms} | {r.n_ri} | {r.pdal_mae:.1f} | {r.mse_mae:.1f} | "
                  f"{r.persistence_mae:.1f} | {r.pdal_bias:+.1f} | {r.mse_bias:+.1f} | {r.pdal_minus_mse:+.2f} "
                  f"[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] |")
    md += ["", f"PDAL better than MSE in {int((ps.pdal_minus_mse < 0).sum())} of {len(ps)} storms. Spearman "
           f"correlation of (PDAL − MSE) with peak intensity: "
           f"{pd.Series(ps.pdal_minus_mse).corr(ps.peak_kt, method='spearman'):+.2f}."]

    # per-storm figure
    fig, ax = plt.subplots(figsize=(5.2, 4.6), facecolor=SURFACE)
    style(ax)
    lim = [0, max(ps.pdal_mae.max(), ps.mse_mae.max()) * 1.22]
    ax.plot(lim, lim, color=TEXT2, linestyle="--", linewidth=1)
    for b, mk in (("AL", "o"), ("EP", "s")):
        q = ps[ps.basin == b]
        sc = ax.scatter(q.mse_mae, q.pdal_mae, s=20 + q.n * 1.5, c=q.peak_kt, cmap="Blues", vmin=30, vmax=160,
                        marker=mk, edgecolors=TEXT2, linewidths=0.6, label=f"{b} (marker size = windows)")
    for r in ps.head(3).itertuples():
        ax.annotate(r.name, (r.mse_mae, r.pdal_mae), fontsize=7, color=TEXT, xytext=(4, -8), textcoords="offset points")
    for r in ps.tail(3).itertuples():
        ax.annotate(r.name, (r.mse_mae, r.pdal_mae), fontsize=7, color=TEXT, xytext=(4, 3), textcoords="offset points")
    cb = fig.colorbar(sc, ax=ax, fraction=0.046)
    cb.set_label("Peak intensity (kt)", fontsize=8, color=TEXT2)
    cb.ax.tick_params(labelsize=7, colors=TEXT2)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Tuned MSE ΔI24 MAE (kt)", fontsize=8, color=TEXT2)
    ax.set_ylabel("PDAL + kNN ΔI24 MAE (kt)", fontsize=8, color=TEXT2)
    ax.set_title("Per-storm ΔI24 MAE, 2023 validation (below the line: PDAL better)", fontsize=9, color=TEXT)
    ax.legend(fontsize=7, frameon=False, labelcolor=TEXT, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "per_storm.png", dpi=150)
    plt.close(fig)

    gallery(T, TR, VA, ev, pd_prods[0], names)
    (OUT / "errors.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    json.dump({"per_storm": ps.to_dict("records"), "situations": sit.to_dict("records")},
              open(OUT / "errors.json", "w"), indent=1, default=float)
    print("\n".join(md))


def pick_examples(dI, pred, p_ri, storms):
    """2 good (smallest error among |dI24| >= 15 kt), 2 RI misses (observed RI, lowest forecast), 2 large errors
    (largest error among non-RI windows); at most one window per storm across the gallery."""
    err = np.abs(pred - dI)
    used, out = set(), []

    def take(order, kind, n=2):
        for i in order:
            if storms[i] not in used:
                used.add(storms[i])
                out.append((kind, int(i)))
                if sum(k == kind for k, _ in out) == n:
                    return
    good = np.flatnonzero(np.abs(dI) >= 15)
    take(good[np.argsort(err[good])], "worked well")
    ri = np.flatnonzero(dI >= RI_KT)
    take(ri[np.argsort(pred[ri])], "RI miss")
    nonri = np.flatnonzero(dI < RI_KT)
    take(nonri[np.argsort(-err[nonri])], "large error")
    return out


def gallery(T, TR, VA, ev, prod, names):
    """6 rows: query frames (t-6 h, t-3 h, t) beside the top-3 analogs' frame at t (PDAL seed 0, frozen config)."""
    idx_ev = np.flatnonzero(ev)
    ex = pick_examples(VA["dI"][ev], prod["dI24"][ev], prod["p_ri"][ev], VA["storm"][ev])
    fig, axes = plt.subplots(len(ex), 6, figsize=(13, 2.45 * len(ex)), facecolor=SURFACE)

    def frame(storm, t, offset_h=0):
        df = pd.read_csv(PATHS.storm_windows / f"{storm}.csv")
        tt = (pd.Timestamp(str(t)) + pd.Timedelta(hours=offset_h)).strftime("%Y-%m-%dT%H:%M:%SZ")
        hits = np.flatnonzero(df["time"].to_numpy() == tt)
        if not len(hits):
            raise ValueError(f"gallery: {storm} has no frame at {tt}")
        img = np.load(PATHS.storm_windows / f"{storm}.npy", mmap_mode="r")[int(hits[0])]
        return np.clip((np.array(img) - 180) / 140, 0, 1)

    for r, (kind, j) in enumerate(ex):
        i = idx_ev[j]
        s, t = VA["storm"][i], VA["time"][i]
        for c, off in enumerate((-6, -3, 0)):
            ax = axes[r, c]
            ax.imshow(frame(s, t, off), cmap="gray", vmin=0, vmax=1)
            ax.set_axis_off()
            ttl = f"t{off:+d} h" if off else "t"
            if c == 0:
                ttl = (f"{kind.upper()}\n{names.get(s, s).title()} {t[:13].replace('T', ' ')}Z, {VA['I'][i]:.0f} kt\n"
                       f"obs ΔI24 {VA['dI'][i]:+.0f}, fcst {prod['dI24'][i]:+.0f} kt, P(RI) {prod['p_ri'][i]:.2f}\n{ttl}")
            ax.set_title(ttl, fontsize=7, color=TEXT, loc="left")
        for c, a in enumerate(prod["top3"][i]):
            ax = axes[r, 3 + c]
            ax.imshow(frame(TR["storm"][a], TR["time"][a]), cmap="gray", vmin=0, vmax=1)
            ax.set_axis_off()
            ax.set_title(f"Analog {c + 1}: {names.get(TR['storm'][a], TR['storm'][a]).title()} "
                         f"{str(TR['time'][a])[:10]}\n{TR['I'][a]:.0f} kt, ΔI24 {TR['dI'][a]:+.0f} kt", fontsize=7,
                         color=TEXT, loc="left")
    fig.suptitle("Validation queries (three frames, left) beside their three nearest train analogs (frame at t). "
                 "Cold cloud tops are dark. PDAL seed 0, frozen configuration (k = 50, top 3 shown).",
                 fontsize=9, color=TEXT2)
    fig.tight_layout()
    fig.savefig(OUT / "gallery.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
