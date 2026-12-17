"""Exploration v1 (rules: docs/results/explore_rules.md). Validation (2023) and the env_v2 leave-one-season-out
folds; the 2024-2025 test years are never read.
  a. probabilistic analogs vs a SHIPS-IR quantile GBT (CRPS, coverage, spread-skill), validation and LOSO
  b. 48 h and 72 h leads from the same retrieved analogs vs SHIPS-IR GBT per lead (validation)
  c. 24 h-history (6-frame) PDAL encoder vs the 3-frame one, standalone and inside SHIPS-IR + analogs (validation)
    encoder_job(seed) -> <OUT>/hist24_s<seed>/result.npz ; main() -> <OUT>/results.json, results_tables.md, figure
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from tc_analogs import encoder, env_v2, v1, v2, v3
from tc_analogs import env_features as EF
from tc_analogs import v2b_metrics as M
from tc_analogs.env_v0 import image_distances, rerank
from tc_analogs.paths import PATHS, REPO_ROOT
from tc_analogs.v2b_report import load

OUT = PATHS.exports / "explore_v1"
TAUS = np.round(np.arange(0.05, 0.951, 0.05), 2)
K, W = EF.K, EF.W
LEADS = (48, 72)
HIST24 = dict(history=8, positions=(0, 2, 4, 6, 7, 8))  # t-24, -18, -12, -6, -3 h, t
N_CI = {"n": 0}


def encoder_job(seed):
    tr_ids, va_ids = v1.splits()
    return encoder.train_encoder(OUT / f"hist24_s{seed}", tr_ids, seed=seed, select_ids=va_ids,
                                 embed={"tr": tr_ids, "va": va_ids}, **HIST24)


# ---- shared ----------------------------------------------------------------------------------------------------

def neighbours(d_img, q_storms, db_storms, Zq, Zdb, leave_storm_out):
    """Re-ranked analog indices [Q, K] and combined distances (as env_v1.analog_products ranks them)."""
    d = np.array(d_img, dtype=np.float32, copy=True)
    if leave_storm_out:
        d[np.asarray(q_storms)[:, None] == np.asarray(db_storms)[None, :]] = np.inf
    idx, dist = rerank(d, db_storms, Zq, Zdb, K, W)
    if leave_storm_out and (np.asarray(db_storms)[idx] == np.asarray(q_storms)[:, None]).any():
        raise AssertionError("a query retrieved its own storm")
    return idx, dist, np.take_along_axis(d, idx, 1).mean(1)


def idw(dist):
    w = 1.0 / (np.asarray(dist, np.float64) + 1e-6)
    return w / w.sum(1, keepdims=True)


def ci_d(d, boots, mask=None):
    N_CI["n"] += 1
    if mask is None:
        return M.ci([d[b].mean() for b in boots])[:2]
    return M.ci([d[b[mask[b]]].mean() if mask[b].any() else np.nan for b in boots])[:2]


def mae_table(arms, refs, storms, y, groups):
    """arms {name: [forecast per seed]}: per-window seed-mean absolute errors, point MAEs per group, paired CIs
    (arm - ref) for every (arm, ref) pair listed in refs [(arm, ref)]."""
    boots = M.storm_bootstrap(storms, n=1000, seed=0)
    ae = {a: np.mean([np.abs(f - y) for f in fs], 0) for a, fs in arms.items()}
    point = {a: {g: float(e[m].mean()) for g, m in groups.items()} for a, e in ae.items()}
    diff = {f"{a}-{r}": {g: {"point": float((ae[a] - ae[r])[m].mean()), "ci": ci_d(ae[a] - ae[r], boots, m)}
                         for g, m in groups.items()} for a, r in refs}
    return {"n": int(len(y)), "n_storms": int(len(np.unique(storms))), "point": point, "diff": diff}


def hgb_params_reg(params, wide):
    from sklearn.ensemble import HistGradientBoostingRegressor
    extra = dict(early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, max_leaf_nodes=None) if wide \
        else {}
    return lambda **kw: HistGradientBoostingRegressor(random_state=0, **extra, **params, **kw)


# ---- a. probabilistic ------------------------------------------------------------------------------------------

def weighted_quantiles(vals, w, taus=TAUS):
    o = np.argsort(vals, 1, kind="stable")
    v, ww = np.take_along_axis(vals, o, 1), np.take_along_axis(w, o, 1)
    c = np.cumsum(ww, 1)
    c /= c[:, -1:]
    return np.stack([v[np.arange(len(v)), np.argmax(c >= t - 1e-12, 1)] for t in taus], 1)


def crps_quantile(q, y, taus=TAUS):
    u = y[:, None] - q
    return 2.0 / len(taus) * (u * (taus[None, :] - (u < 0))).sum(1)


def crps_ensemble(vals, w, y):
    t1 = (w * np.abs(vals - y[:, None])).sum(1)
    t2 = 0.5 * (w[:, :, None] * w[:, None, :] * np.abs(vals[:, :, None] - vals[:, None, :])).sum((1, 2))
    return t1 - t2


def prob_scores(q, y):
    med = q[:, list(TAUS).index(0.5)]
    lo80, hi80 = q[:, list(TAUS).index(0.1)], q[:, list(TAUS).index(0.9)]
    lo90, hi90 = q[:, 0], q[:, -1]
    return {"crps": crps_quantile(q, y), "cov80": ((y >= lo80) & (y <= hi80)).astype(float), "w80": hi80 - lo80,
            "cov90": ((y >= lo90) & (y <= hi90)).astype(float), "w90": hi90 - lo90, "abs_err_med": np.abs(y - med)}


def quantile_gbt(make, Xtr, ytr, Xte):
    q = np.stack([make(loss="quantile", quantile=float(t)).fit(Xtr, ytr).predict(Xte) for t in TAUS], 1)
    return np.sort(q, 1)


def summarize_prob(S_an, S_q, crps_exact, storms):
    from scipy.stats import spearmanr
    boots = M.storm_bootstrap(storms, n=1000, seed=0)
    out = {}
    for name, S in (("analogs", S_an), ("quantile_shipsir", S_q)):
        rho = spearmanr(S["w80"], S["abs_err_med"]).statistic
        qs = np.quantile(S["w80"], np.linspace(0, 1, 6))
        b = np.clip(np.searchsorted(qs, S["w80"], side="right") - 1, 0, 4)
        out[name] = {"crps": float(S["crps"].mean()), "cov80": float(S["cov80"].mean()), "w80": float(S["w80"].mean()),
                     "cov90": float(S["cov90"].mean()), "w90": float(S["w90"].mean()), "spread_skill_rho": float(rho),
                     "bins": [{"spread": float(S["w80"][b == i].mean()), "abs_err": float(S["abs_err_med"][b == i].mean())}
                              for i in range(5)]}
    out["analogs"]["crps_exact_ensemble"] = float(crps_exact.mean())
    d = S_an["crps"] - S_q["crps"]
    out["diff_crps"] = {"point": float(d.mean()), "ci": ci_d(d, boots)}
    for k in ("cov80", "cov90"):
        dd = S_an[k] - S_q[k]
        out[f"diff_{k}"] = {"point": float(dd.mean()), "ci": ci_d(dd, boots)}
    out["n"], out["n_storms"] = int(len(storms)), int(len(np.unique(storms)))
    return out


def part_a(F, nbrs_val):
    TR, VA, full, tr_rows, va_rows = F["TR"], F["VA"], F["full"], F["tr_rows"], F["va_rows"]
    y = VA["dI"][va_rows]
    # validation: seed-averaged per-window scores
    S_list, ex = [], []
    for idx, dist, _ in nbrs_val:
        vals, w = TR["dI"][idx], idw(dist)
        S_list.append(prob_scores(weighted_quantiles(vals, w), y))
        ex.append(crps_ensemble(vals, w, y))
    S_an = {k: np.mean([s[k] for s in S_list], 0) for k in S_list[0]}
    _, p = EF.tuned("reg", full["tr"][tr_rows], TR["dI"][tr_rows], TR["storm"][tr_rows], 0)
    q = quantile_gbt(hgb_params_reg(p, wide=False), full["tr"][tr_rows], TR["dI"][tr_rows], full["va"][va_rows])
    S_q = prob_scores(q, y)
    val = summarize_prob(S_an, S_q, np.mean(ex, 0), VA["storm"][va_rows])
    val["shipsir_params"] = p
    # LOSO pooled
    A = env_v2.all_windows()
    S_an_l, S_q_l, ex_l, st_l = [], [], [], []
    for S in env_v2.SEASONS:
        z = dict(np.load(env_v2.OUT / f"fold_{S}.npz", allow_pickle=False))
        ho, trn = z["ho"], z["trn"]
        yy = A["dI"][ho]
        vals, w = A["dI"][z["nbr_ho"]], idw(z["nbr_dist_ho"])
        S_an_l.append(prob_scores(weighted_quantiles(vals, w), yy))
        ex_l.append(crps_ensemble(vals, w, yy))
        pr = json.loads(str(z["params"]))["shipsir"]["reg"]
        S_q_l.append(prob_scores(quantile_gbt(hgb_params_reg(pr, wide=True), A["full"][trn], A["dI"][trn],
                                              A["full"][ho]), yy))
        st_l.append(A["storm"][ho])
        print(f"a: LOSO fold {S} done", flush=True)
    cat = lambda L: {k: np.concatenate([s[k] for s in L]) for k in L[0]}  # noqa: E731
    loso = summarize_prob(cat(S_an_l), cat(S_q_l), np.concatenate(ex_l), np.concatenate(st_l))
    loso["pass"] = bool(loso["diff_crps"]["ci"][1] < 0)
    val["pass_secondary"] = bool(val["diff_crps"]["ci"][1] < 0)
    return {"validation": val, "loso": loso}


# ---- b. longer leads -------------------------------------------------------------------------------------------

def fix_intensity(storms, times, lead_h):
    """HURDAT2 intensity at anchor + lead_h when that time is a synoptic best-track record of the storm (any
    status), else NaN. Read through hurricane-intensity's parser (refuses sealed storms)."""
    from hurricane_intensity import config, hurdat2

    out = np.full(len(storms), np.nan)
    t = pd.to_datetime(pd.Series(np.asarray(times, str)), utc=True) + pd.Timedelta(hours=lead_h)
    for s in np.unique(storms):
        if int(str(s)[-4:]) > 2023:
            raise ValueError("2024+ storm")
        path = config.HURDAT2_CACHE_PATH if str(s).startswith("AL") else hurdat2.verify_pinned_hurdat2(
            config.HURDAT2_EP_CACHE_PATH)
        _, fx = hurdat2.parse_storm(str(s), path, include_statuses=("TD", "TS", "HU", "EX", "SD", "SS", "LO", "WV",
                                                                    "DB"))
        syn = fx[(fx["time"].dt.hour % 6 == 0) & (fx["time"].dt.minute == 0)]
        lut = dict(zip(syn["time"], syn["wind_kt"].astype(float)))
        m = np.flatnonzero(np.asarray(storms) == s)
        out[m] = [lut.get(tt, np.nan) for tt in t.iloc[m]]
    return out


def lead_products(idx, dist, meand, db_dIL, db_I):
    w = idw(dist)
    v = db_dIL[idx]
    ok = np.isfinite(v)
    w = np.where(ok, w, 0.0)
    s = w.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        wn = w / s[:, None]
    fc = np.where(s > 0, np.nansum(wn * np.where(ok, v, 0.0), 1), np.nan)
    now = np.where(s > 0, (wn * db_I[idx]).sum(1), np.nan)
    return np.column_stack([fc, now, meand]), ok.sum(1)


def part_b(F, nbrs_val, nbrs_tr):
    TR, VA, full, tr_rows, va_rows = F["TR"], F["VA"], F["full"], F["tr_rows"], F["va_rows"]
    res = {}
    for L in LEADS:
        I_db = fix_intensity(TR["storm"], TR["time"], L)
        db_dIL = I_db - TR["I"]
        I_va = fix_intensity(VA["storm"][va_rows], VA["time"][va_rows], L)
        y_all = I_va - VA["I"][va_rows]
        tr_ok = np.isfinite(db_dIL[tr_rows])
        P_va = [lead_products(i, d, m, db_dIL, TR["I"]) for i, d, m in nbrs_val]
        P_tr = [lead_products(i, d, m, db_dIL, TR["I"]) for i, d, m in nbrs_tr]
        ev = np.isfinite(y_all) & np.all([np.isfinite(p[0][:, 0]) for p in P_va], 0)
        n_drop_nonbr = int((np.isfinite(y_all) & ~ev).sum())
        trm = tr_ok & np.all([np.isfinite(p[0][:, 0]) for p in P_tr], 0)
        Xtr, Xva = full["tr"][tr_rows][trm], full["va"][va_rows][ev]
        ytr, gtr, y = db_dIL[tr_rows][trm], TR["storm"][tr_rows][trm], y_all[ev]
        reg, p_s = EF.tuned("reg", Xtr, ytr, gtr, 0)
        arms = {"persistence": [np.zeros(ev.sum())], "shipsir": [reg.predict(Xva)], "shipsir+analogs": [],
                "analogs": []}
        for s, ((pv, nv), (pt, _)) in enumerate(zip(P_va, P_tr)):
            r, _ = EF.tuned("reg", np.column_stack([Xtr, pt[trm]]), ytr, gtr, s)
            arms["shipsir+analogs"].append(r.predict(np.column_stack([Xva, pv[ev]])))
            arms["analogs"].append(pv[ev, 0])
        storms = VA["storm"][va_rows][ev]
        groups = {"all": np.ones(len(y), bool), "intensifying": y > 5}
        t = mae_table(arms, [("shipsir+analogs", "shipsir"), ("analogs", "shipsir"), ("shipsir", "persistence")],
                      storms, y, groups)
        t["n_eligible_before_neighbour_drop"] = int(np.isfinite(y_all).sum())
        t["n_dropped_no_neighbour"] = n_drop_nonbr
        t["n_train_rows"] = int(trm.sum())
        t["mean_valid_neighbours_val"] = float(np.mean([nv[ev].mean() for _, nv in P_va]))
        t["shipsir_params"] = p_s
        d = t["diff"]["shipsir+analogs-shipsir"]["all"]
        t["pass"] = bool(d["ci"][1] < 0)
        res[f"{L}h"] = t
        print(f"b: lead {L} h done ({t['n']} windows)", flush=True)
    res["pass_any"] = any(res[f"{L}h"]["pass"] for L in LEADS)
    return res


# ---- c. 24 h-history encoder -----------------------------------------------------------------------------------

def part_c(F):
    TR, VA, full, tr_rows, va_rows, Z = F["TR"], F["VA"], F["full"], F["tr_rows"], F["va_rows"], F["Z"]
    key = lambda s, t: pd.Index([f"{a}|{b}" for a, b in zip(s, t)])  # noqa: E731
    k_tr, k_va = key(TR["storm"], TR["time"]), key(VA["storm"], VA["time"])
    runs = [dict(np.load(OUT / f"hist24_s{s}" / "result.npz", allow_pickle=False)) for s in (0, 1, 2)]
    h_tr, h_va = key(runs[0]["tr_storm"], runs[0]["tr_time"]), key(runs[0]["va_storm"], runs[0]["va_time"])
    for r in runs[1:]:
        assert (key(r["tr_storm"], r["tr_time"]) == h_tr).all() and (key(r["va_storm"], r["va_time"]) == h_va).all()
    pos_tr, pos_va = h_tr.get_indexer(k_tr), h_va.get_indexer(k_va)  # -1 = no 24 h history
    if (h_tr.get_indexer(h_tr) < 0).any() or not set(h_tr).issubset(set(k_tr)) or not set(h_va).issubset(set(k_va)):
        raise ValueError("24 h-history windows are not a subset of the 3-frame windows")
    db = np.flatnonzero(pos_tr >= 0)
    trr = np.intersect1d(tr_rows, db)
    q = va_rows[pos_va[va_rows] >= 0]
    y_tr, g_tr, y = TR["dI"][trr], TR["storm"][trr], VA["dI"][q]
    reg, p_s = EF.tuned("reg", full["tr"][trr], y_tr, g_tr, 0)
    arms = {"shipsir": [reg.predict(full["va"][q])]}
    embs = {"3frame": [(r["tr_emb"], r["val_emb"]) for r in (load(v3.run_dir("base", s) / "result.npz")
                                                            for s in v3.SEEDS)],
            "hist24": [(r["emb_tr"][pos_tr], r["emb_va"][np.maximum(pos_va, 0)]) for r in runs]}
    for name, E in embs.items():
        arms[f"shipsir+{name}"], arms[name] = [], []
        for s, (tr_e, va_e) in enumerate(E):
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            Edb = torch.as_tensor(tr_e[db], dtype=torch.float32, device=dev)
            d_tr = torch.cdist(torch.as_tensor(tr_e[trr], dtype=torch.float32, device=dev), Edb).cpu().numpy()
            d_q = torch.cdist(torch.as_tensor(va_e[q], dtype=torch.float32, device=dev), Edb).cpu().numpy()
            a_tr, _ = EF.analog_products(d_tr, TR["storm"][trr], TR["storm"][db], Z["tr"][trr], Z["tr"][db],
                                         TR["I"][db], TR["dI"][db], W, leave_storm_out=True)
            a_q, _ = EF.analog_products(d_q, VA["storm"][q], TR["storm"][db], Z["va"][q], Z["tr"][db],
                                        TR["I"][db], TR["dI"][db], W, leave_storm_out=False)
            r, _ = EF.tuned("reg", np.column_stack([full["tr"][trr], a_tr]), y_tr, g_tr, s)
            arms[f"shipsir+{name}"].append(r.predict(np.column_stack([full["va"][q], a_q])))
            arms[name].append(a_q[:, 0])
        print(f"c: {name} done", flush=True)
    import pandas as pd_
    from tc_analogs.paths import CONFIGS
    first = pd_.read_csv(CONFIGS / "analog_storms.csv").set_index("atcf_id")["first_fix"]
    storms = VA["storm"][q]
    age = ((pd_.to_datetime(pd_.Series(VA["time"][q]), utc=True)
            - pd_.to_datetime(first.reindex(storms).to_numpy(), utc=True)).dt.total_seconds() / 3600).to_numpy()
    t = mae_table(arms, [("shipsir+hist24", "shipsir"), ("shipsir+3frame", "shipsir"),
                         ("shipsir+hist24", "shipsir+3frame"), ("hist24", "3frame")], storms, y, EF.groups(y, age))
    t["n_db"], t["n_train_rows"], t["n_val_with_history_of_546"] = int(len(db)), int(len(trr)), int(len(q))
    t["encoders"] = [{"best_epoch": int(r["best_epoch"]), "epochs_run": int(r["epochs_run"]),
                      "best_sel": float(r["best_sel"]), "train_min": float(r["train_s"]) / 60,
                      "peak_ram_pct": float(r["peak_ram_pct"]), "max_gpu_gb": float(r["max_gpu_gb"])} for r in runs]
    t["shipsir_params"] = p_s
    t["pass"] = bool(t["diff"]["shipsir+hist24-shipsir"]["all"]["ci"][1] < 0)
    return t


# ---- main ------------------------------------------------------------------------------------------------------

def validation_neighbours(F):
    TR, VA, Z, tr_rows, va_rows = F["TR"], F["VA"], F["Z"], F["tr_rows"], F["va_rows"]
    nv, nt = [], []
    for s in v3.SEEDS:
        r = load(v3.run_dir("base", s) / "result.npz")
        tr_e, va_e = r["tr_emb"], r["val_emb"]
        nv.append(neighbours(image_distances(va_e, tr_e, va_rows), VA["storm"][va_rows], TR["storm"],
                             Z["va"][va_rows], Z["tr"], False))
        d_tr = torch.cdist(torch.as_tensor(tr_e[tr_rows], dtype=torch.float32),
                           torch.as_tensor(tr_e, dtype=torch.float32)).numpy()
        nt.append(neighbours(d_tr, TR["storm"][tr_rows], TR["storm"], Z["tr"][tr_rows], Z["tr"], True))
    return nv, nt


def figure(a, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for j, setting in enumerate(("validation", "loso")):
        for name, c in (("analogs", "tab:blue"), ("quantile_shipsir", "tab:orange")):
            b = a[setting][name]["bins"]
            ax[j].plot([x["spread"] for x in b], [x["abs_err"] for x in b], "o-", color=c,
                       label=f"{'Analogs' if name == 'analogs' else 'Quantile SHIPS-IR'} "
                             f"(ρ = {a[setting][name]['spread_skill_rho']:.2f})")
        ax[j].set_title("2023 validation" if setting == "validation" else "Leave-one-season-out (2017–2023)",
                        fontsize=10)
        ax[j].set_xlabel("80% interval width (kt), quintile mean")
        ax[j].legend(fontsize=8)
    ax[0].set_ylabel("Mean |ΔI24 − median| (kt)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    F = EF.build()
    nv, nt = validation_neighbours(F)
    v1.ram_check("explore after neighbours", OUT / "events.log")
    res = {"a": part_a(F, nv)}
    v1.ram_check("explore after a", OUT / "events.log")
    res["b"] = part_b(F, nv, nt)
    v1.ram_check("explore after b", OUT / "events.log")
    res["c"] = part_c(F)
    res["n_ci_differences"], res["n_rule_comparisons"] = N_CI["n"], 5
    figure(res["a"], REPO_ROOT / "docs" / "results" / "figures" / "explore_spread_skill.png")
    json.dump(res, open(OUT / "results.json", "w"), indent=1,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else (int(o) if isinstance(o, np.integer)
                                                                         else float(o)))
    md = tables_md(res)
    (OUT / "results_tables.md").write_text(md, encoding="utf-8")
    print(md)


def _ci(c, d=2):
    s = f"[{c[0]:+.{d}f}, {c[1]:+.{d}f}]"
    return f"**{s}**" if c[1] < 0 or c[0] > 0 else s


def tables_md(res):
    md = [f"CI-bearing differences: {res['n_ci_differences']}; rule comparisons: {res['n_rule_comparisons']}.", "",
          "### a. Probabilistic analogs vs quantile SHIPS-IR (ΔI24, kt)", "",
          "| Setting | Method | CRPS (19-quantile) | Exact ensemble CRPS | 80% cov | 80% width | 90% cov | 90% width | "
          "Spread–skill ρ |", "|---|---|---|---|---|---|---|---|---|"]
    for s in ("validation", "loso"):
        a = res["a"][s]
        for name in ("analogs", "quantile_shipsir"):
            v = a[name]
            md.append(f"| {s} (n={a['n']}, {a['n_storms']} storms) | {name} | {v['crps']:.3f} | "
                      f"{v.get('crps_exact_ensemble', float('nan')):.3f} | {v['cov80']:.3f} | {v['w80']:.1f} | "
                      f"{v['cov90']:.3f} | {v['w90']:.1f} | {v['spread_skill_rho']:.3f} |")
        md.append(f"| {s} | analogs − quantile | {a['diff_crps']['point']:+.3f} {_ci(a['diff_crps']['ci'], 3)} | | "
                  f"{a['diff_cov80']['point']:+.3f} {_ci(a['diff_cov80']['ci'], 3)} | | "
                  f"{a['diff_cov90']['point']:+.3f} {_ci(a['diff_cov90']['ci'], 3)} | | |")
    md += ["", "### b. Longer leads (ΔI_L MAE, kt)", "",
           "| Lead | n (storms) | Persistence | SHIPS-IR | SHIPS-IR + analogs | Analogs alone | SHIPS-IR + analogs − SHIPS-IR | "
           "Analogs − SHIPS-IR | Intensifying: SHIPS-IR + analogs − SHIPS-IR |", "|---|---|---|---|---|---|---|---|---|"]
    for L in LEADS:
        t = res["b"][f"{L}h"]
        p, d = t["point"], t["diff"]
        md.append(f"| {L} h | {t['n']} ({t['n_storms']}) | {p['persistence']['all']:.2f} | {p['shipsir']['all']:.2f} | "
                  f"{p['shipsir+analogs']['all']:.2f} | {p['analogs']['all']:.2f} | "
                  f"{d['shipsir+analogs-shipsir']['all']['point']:+.2f} {_ci(d['shipsir+analogs-shipsir']['all']['ci'])} | "
                  f"{d['analogs-shipsir']['all']['point']:+.2f} {_ci(d['analogs-shipsir']['all']['ci'])} | "
                  f"{d['shipsir+analogs-shipsir']['intensifying']['point']:+.2f} "
                  f"{_ci(d['shipsir+analogs-shipsir']['intensifying']['ci'])} |")
    t = res["c"]
    md += ["", f"### c. 24 h-history encoder ({t['n']} of 546 validation windows with 24 h history, {t['n_storms']} "
           f"storms; database {t['n_db']} train windows; {t['n_train_rows']} GBT training rows)", "",
           "| Arm | ΔI24 MAE | Intensifying | < 48 h | RI cases |", "|---|---|---|---|---|"]
    for a, p in t["point"].items():
        md.append(f"| {a} | {p['all']:.2f} | {p['intensifying']:.2f} | {p['young']:.2f} | {p['ri']:.1f} |")
    md += ["", "| Difference | ΔI24 MAE | Intensifying | < 48 h | RI cases |", "|---|---|---|---|---|"]
    for k, d in t["diff"].items():
        md.append(f"| {k} | " + " | ".join(f"{d[g]['point']:+.2f} {_ci(d[g]['ci'])}" for g in
                                          ("all", "intensifying", "young", "ri")) + " |")
    md += ["", "Encoders: " + json.dumps(t["encoders"])]
    return "\n".join(md) + "\n"
