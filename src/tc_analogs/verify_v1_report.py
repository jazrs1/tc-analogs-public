"""Verification v1 report (rule: docs/results/verify_rule.md, section "Reported"). Reads only the per-fold products
under <exports>/verify_v1/f<S>/ (no training, no images), the gate and check JSONs the queue wrote, and the queue's
queue.log / resources.log. Writes <OUT>/results.json and <OUT>/results_tables.md.

Statistics: paired storm bootstrap, 1,000 resamples, seed 0 (v2b_metrics.storm_bootstrap), 95% percentile CIs.
  1. ΔI24 MAE, MSE features + kNN − MSE head (held-out eval-eligible windows)
  2. nowcast MAE, PDAL + kNN − arm E (the same windows)
  3. |cov_analog − 0.80| − |cov_quantile − 0.80|, coverage recomputed in every resample (env v2's 3,062 windows)
A rule comparison passes when its pooled CI lies entirely below zero. Descriptive: each arm's own CI, per season
(within-season bootstrap), seasons won (first arm's point value lower), the six folds 2017-2022 (fresh bootstrap
over their storms) and the "2023-driven" flag: passes pooled but the six-fold point is not negative or the six-fold
CI includes zero.
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np

from tc_analogs import v2b_metrics as M
from tc_analogs import verify_v1 as V

COMPS = {
    "c1_retrieval_vs_regression": ("ΔI24 MAE (kt)", "MSE features + kNN", "MSE head"),
    "c2_nowcast": ("nowcast I_t MAE (kt)", "PDAL + kNN", "arm E"),
    "c3_interval_calibration": ("|coverage − 0.80|", "analog 80% interval", "quantile SHIPS-IR 80% interval"),
}
N_BOOT, BOOT_SEED, TARGET = 1000, 0, 0.80


class CICounter:
    def __init__(self):
        self.n = {"difference": 0, "arm": 0}

    def ci(self, stat, boots, kind):
        self.n[kind] += 1
        return list(M.ci([stat(b) for b in boots])[:2])


def _keys(storm, time):
    return np.array([f"{s}|{t}" for s, t in zip(storm, time)])


def load_windows(seasons, root=None):
    """Pooled per-window arrays. Comparisons 1-2: held-out eval-eligible windows, every arm aligned by
    (storm, anchor time) with one truth array. Comparison 3: env v2's held-out SHIPS-complete windows."""
    root = root or V.root()
    W = {k: [] for k in ("storm", "season", "dI", "I", "knn_dI", "head_dI", "pdal_I", "E_I")}
    C = {k: [] for k in ("storm", "season", "cov_analog", "cov_quant")}
    for S in seasons:
        d = root / f"f{S}"
        m = dict(np.load(d / "mse" / "result.npz", allow_pickle=False))
        e = dict(np.load(d / "E" / "result.npz", allow_pickle=False))
        p = dict(np.load(d / "pdal.npz", allow_pickle=False))
        km = _keys(m["ho_storm"], m["ho_time"])
        for name, z, st in (("E", e, "ho_storm"), ("pdal", p, "ho_storm")):
            if not np.array_equal(_keys(z[st], z["ho_time"]), km):
                raise AssertionError(f"fold {S}: {name} held-out windows differ from the MSE run's")
            if not np.array_equal(z["ho_eval"].astype(bool), m["ho_eval"].astype(bool)):
                raise AssertionError(f"fold {S}: {name} eval flags differ")
        if not (np.allclose(e["ho_kt"], m["ho_I"]) and np.allclose(p["ho_I"], m["ho_I"])
                and np.allclose(p["ho_dI"], m["ho_dI"])):
            raise AssertionError(f"fold {S}: truth arrays differ between arms")
        sea = np.array([V.season(s) for s in m["ho_storm"]])
        if (sea != S).any() or sea.max() > 2023:
            raise AssertionError(f"fold {S}: a window from another season")
        ev = m["ho_eval"].astype(bool)
        for k, v in (("storm", m["ho_storm"]), ("season", sea), ("dI", m["ho_dI"]), ("I", m["ho_I"]),
                     ("knn_dI", m["knn_dI24"]), ("head_dI", m["head_dI24"]), ("pdal_I", p["I_t"]),
                     ("E_I", e["pred"])):
            W[k].append(np.asarray(v)[ev])
        iv = dict(np.load(d / "intervals.npz", allow_pickle=False))
        if (iv["ho_season"] != S).any():
            raise AssertionError(f"fold {S}: interval windows from another season")
        for k, v in (("storm", iv["ho_storm"]), ("season", iv["ho_season"]), ("cov_analog", iv["cov_analog"]),
                     ("cov_quant", iv["cov_quant"])):
            C[k].append(np.asarray(v))
    W = {k: np.concatenate(v) for k, v in W.items()}
    C = {k: np.concatenate(v) for k, v in C.items()}
    return W, C


def stats_defs(W, C):
    """{comparison: (window set, first-arm stat, second-arm stat, difference stat)}, each stat(idx) -> float."""
    ae = {"knn": np.abs(W["knn_dI"] - W["dI"]), "head": np.abs(W["head_dI"] - W["dI"]),
          "pdal": np.abs(W["pdal_I"] - W["I"]), "E": np.abs(W["E_I"] - W["I"])}
    ca, cq = C["cov_analog"].astype(float), C["cov_quant"].astype(float)
    err = lambda c: (lambda i: abs(float(c[i].mean()) - TARGET))  # noqa: E731
    mean = lambda a: (lambda i: float(a[i].mean()))  # noqa: E731
    d1, d2 = ae["knn"] - ae["head"], ae["pdal"] - ae["E"]
    return {
        "c1_retrieval_vs_regression": ("W", mean(ae["knn"]), mean(ae["head"]), mean(d1)),
        "c2_nowcast": ("W", mean(ae["pdal"]), mean(ae["E"]), mean(d2)),
        "c3_interval_calibration": ("C", err(ca), err(cq), lambda i: err(ca)(i) - err(cq)(i)),
    }, {"coverage_analog": mean(ca), "coverage_quant": mean(cq)}


def compute(W, C, seasons=V.SEASONS):
    cnt = CICounter()
    defs, cov = stats_defs(W, C)
    sets = {"W": W, "C": C}
    res = {"n_windows_c1_c2": int(len(W["dI"])), "n_storms_c1_c2": int(len(np.unique(W["storm"]))),
           "n_windows_c3": int(len(C["storm"])), "n_storms_c3": int(len(np.unique(C["storm"])))}
    pooled_boots = {s: M.storm_bootstrap(sets[s]["storm"], n=N_BOOT, seed=BOOT_SEED) for s in sets}
    allix = {s: np.arange(len(sets[s]["storm"])) for s in sets}
    comps = {}
    for name, (s, f1, f2, fd) in defs.items():
        boots, ix = pooled_boots[s], allix[s]
        point = fd(ix)
        ci = cnt.ci(fd, boots, "difference")
        c = {"set": s, "arm1": {"point": f1(ix), "ci": cnt.ci(f1, boots, "arm")},
             "arm2": {"point": f2(ix), "ci": cnt.ci(f2, boots, "arm")},
             "diff": {"point": point, "ci": ci}, "pass": bool(ci[1] < 0)}
        per, won = {}, 0
        sea = sets[s]["season"]
        for S in seasons:
            m = np.flatnonzero(sea == S)
            if not len(m):
                continue
            b = [m[bb] for bb in M.storm_bootstrap(sets[s]["storm"][m], n=N_BOOT, seed=BOOT_SEED)]
            per[int(S)] = {"n": int(len(m)), "n_storms": int(len(np.unique(sets[s]["storm"][m]))),
                           "arm1": f1(m), "arm2": f2(m), "diff": fd(m), "ci": cnt.ci(fd, b, "difference")}
            won += f1(m) < f2(m)
        c["per_season"], c["seasons_won"], c["n_seasons"] = per, int(won), len(per)
        six = np.flatnonzero(sea <= 2022)
        if len(six):
            b = [six[bb] for bb in M.storm_bootstrap(sets[s]["storm"][six], n=N_BOOT, seed=BOOT_SEED)]
            sp, sci = fd(six), cnt.ci(fd, b, "difference")
            c["six_fold"] = {"n": int(len(six)), "point": sp, "ci": sci}
            c["driven_by_2023"] = (bool(sp >= 0 or sci[1] >= 0) if c["pass"] else None)
        else:
            c["six_fold"], c["driven_by_2023"] = None, None
        comps[name] = c
    # coverages themselves (descriptive, own CIs)
    bc = pooled_boots["C"]
    res["coverage"] = {k: {"point": f(allix["C"]), "ci": cnt.ci(f, bc, "arm")} for k, f in cov.items()}
    res["comparisons"] = comps
    res["n_ci"] = {"differences": cnt.n["difference"], "single_arm": cnt.n["arm"],
                   "total": cnt.n["difference"] + cnt.n["arm"], "rule_comparisons": 3}
    return res


PEAK_RE = re.compile(r"^(\S+ \S+)\s+(.+?)\s+PEAK system RAM ([\d.]+)%\s+tree ([\d.]+) GB\s+GPU ([\d.]+) GB")


def queue_logs(out):
    """PEAK lines (smoke jobs excluded) from resources.log and pause / RAM-wait lines from queue.log."""
    peaks, pauses = {}, []
    res, q = out / "resources.log", out / "queue.log"
    if res.exists():
        for ln in res.read_text(encoding="utf-8", errors="replace").splitlines():
            m = PEAK_RE.match(ln)
            if m and not m.group(2).startswith("smoke"):
                peaks.setdefault(m.group(2), []).append({"time": m.group(1), "sys_ram_pct": float(m.group(3)),
                                                         "tree_gb": float(m.group(4)), "gpu_gb": float(m.group(5))})
    if q.exists():
        for ln in q.read_text(encoding="utf-8", errors="replace").splitlines():
            if ("PAUSE (RAM)" in ln or "PAUSE (file)" in ln or "waiting for RAM" in ln) and "smoke" not in ln:
                pauses.append(ln)
    return peaks, pauses


def training(seasons, root):
    out = {}
    for S in seasons:
        for model in ("mse", "E"):
            p = root / f"f{S}" / model / "result.npz"
            if not p.exists():
                continue
            z = np.load(p, allow_pickle=False)
            out[f"f{S}_{model}"] = {"train_min": float(z["train_s"]) / 60, "epochs": int(z["epochs_run"]),
                                    "n_train_windows": int(z["n_train"]), "in_process_peak_ram_pct": float(z["peak_ram_pct"]),
                                    "max_gpu_gb": float(z["max_gpu_gb"])}
    return out


def _read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def main(seasons=V.SEASONS, root=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    root = root or V.root()
    W, C = load_windows(seasons, root)
    res = compute(W, C, seasons)
    res["seasons"] = list(seasons)
    a2 = root / "gates_2023_amendment2.json"  # verify_rule.md amendment 2 (the gate that decided the run)
    res["gates_2023"] = _read_json(a2 if a2.exists() else root / "gates_2023.json")
    res["amendment2_seed_bands"] = _read_json(root / "amendment2_seed_bands.json")
    res["interval_check"] = _read_json(root / "interval_check.json")
    ic = res["interval_check"]
    res["comparisons"]["c3_interval_calibration"]["reproduction_ok"] = bool(ic and ic.get("pass"))
    res["training"] = training(seasons, root)
    res["queue_peaks"], res["pauses"] = queue_logs(root)
    res["verdicts"] = {k: ("PASS" if c["pass"] else "FAIL") for k, c in res["comparisons"].items()}
    if not res["comparisons"]["c3_interval_calibration"]["reproduction_ok"]:
        res["verdicts"]["c3_interval_calibration"] += " (explore_v1 reproduction check not passed)"
    res["storms_c1_c2"] = sorted(np.unique(W["storm"]).tolist())
    json.dump(res, open(root / "results.json", "w"), indent=1,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else (int(o) if isinstance(o, np.integer)
                                                                         else float(o)))
    md = tables_md(res)
    (root / "results_tables.md").write_text(md, encoding="utf-8")
    print(md)
    return res


def _ci(c, d=2):
    s = f"[{c[0]:+.{d}f}, {c[1]:+.{d}f}]"
    return f"**{s}**" if c[1] < 0 or c[0] > 0 else s


def _pc(x, d=2):
    return f"{x['point']:.{d}f} [{x['ci'][0]:.{d}f}, {x['ci'][1]:.{d}f}]"


def tables_md(res):
    C = res["comparisons"]
    nd = {"c1_retrieval_vs_regression": 2, "c2_nowcast": 2, "c3_interval_calibration": 3}
    md = [f"Verification v1 (leave-one-season-out, seasons {res['seasons'][0]}–{res['seasons'][-1]}). "
          f"Comparisons 1–2: {res['n_windows_c1_c2']} held-out eval-eligible windows ({res['n_storms_c1_c2']} storms); "
          f"comparison 3: {res['n_windows_c3']} windows ({res['n_storms_c3']} storms). Storm bootstrap {N_BOOT}, "
          f"seed {BOOT_SEED}. CIs reported: {res['n_ci']['total']} ({res['n_ci']['differences']} differences, "
          f"{res['n_ci']['single_arm']} single-arm); rule comparisons: 3, no multiplicity correction.", "",
          "## Rule comparisons", "", "| Comparison | Metric | First − second | 95% CI | Verdict |", "|---|---|---|---|---|"]
    for k, (metric, a1, a2) in COMPS.items():
        c, d = C[k], nd[k]
        md.append(f"| {a1} − {a2} | {metric} | {c['diff']['point']:+.{d}f} | {_ci(c['diff']['ci'], d)} | "
                  f"{res['verdicts'][k]} |")
    md += ["", "## Pooled table (each arm with its own CI)", "", "| Arm | Metric | Value [95% CI] |", "|---|---|---|"]
    for k, (metric, a1, a2) in COMPS.items():
        c, d = C[k], nd[k]
        md.append(f"| {a1} | {metric} | {_pc(c['arm1'], d)} |")
        md.append(f"| {a2} | {metric} | {_pc(c['arm2'], d)} |")
    cv = res["coverage"]
    md.append(f"| analog 80% interval | 80% coverage | {_pc(cv['coverage_analog'], 3)} |")
    md.append(f"| quantile SHIPS-IR 80% interval | 80% coverage | {_pc(cv['coverage_quant'], 3)} |")
    md += ["", "## Per season (descriptive; within-season storm-bootstrap CIs)", ""]
    for k, (metric, a1, a2) in COMPS.items():
        c, d = C[k], nd[k]
        md += [f"**{a1} − {a2}** ({metric}). Seasons won by {a1}: {c['seasons_won']} of {c['n_seasons']}.", "",
               f"| Season | n (storms) | {a1} | {a2} | Difference [95% CI] |", "|---|---|---|---|---|"]
        for S, p in c["per_season"].items():
            md.append(f"| {S} | {p['n']} ({p['n_storms']}) | {p['arm1']:.{d}f} | {p['arm2']:.{d}f} | "
                      f"{p['diff']:+.{d}f} {_ci(p['ci'], d)} |")
        md.append("")
    md += ["## Driven by 2023? (descriptive: the six folds 2017–2022)", "",
           "| Comparison | Six-fold n | Six-fold difference [95% CI] | 2023-driven |", "|---|---|---|---|"]
    for k, (metric, a1, a2) in COMPS.items():
        c, d = C[k], nd[k]
        sf = c["six_fold"]
        flag = "n/a (does not pass pooled)" if c["driven_by_2023"] is None else ("yes" if c["driven_by_2023"] else "no")
        cell = "—" if sf is None else f"{sf['point']:+.{d}f} {_ci(sf['ci'], d)}"
        md.append(f"| {a1} − {a2} | {sf['n'] if sf else 0} | {cell} | {flag} |")
    g = res["gates_2023"]
    md += ["", "## Fold-2023 implementation gates", "",
           "Not recorded." if g is None else f"{'PASS' if g.get('pass') else 'FAIL'}: `{json.dumps(g.get('gates'))}`; "
           f"n eval {g.get('n_eval')}; MSE loss max rel. diff {g.get('mse_loss_rel_diff_max', float('nan')):.4f}, "
           f"E {g.get('E_loss_rel_diff_max', float('nan')):.4f}; head ΔI24 MAE {g.get('mse_head_dI24_mae')}; "
           f"E nowcast MAE {g.get('E_nowcast_mae')}; PDAL kNN nowcast MAE {g.get('pdal_knn_nowcast_mae')}."]
    sb = res.get("amendment2_seed_bands")
    if sb:
        md += ["", f"Amendment 2: gate-3 bands from fold-2023 seeds {sb['seeds']} (min − 1, max + 1 kt): "
               f"{json.dumps(g.get('bands'))}; seed values {json.dumps(sb['seed_values'])}; loss tolerance "
               f"{json.dumps(g.get('loss_tol'))}."]
    ic = res["interval_check"]
    md += ["", "Comparison 3 reproduction of explore_v1 (n 3,062, coverages 0.825 / 0.752): "
           + ("not recorded." if ic is None else f"{'PASS' if ic.get('pass') else 'FAIL'} — n {ic.get('n')}, "
              f"analogs {ic.get('cov_analog', float('nan')):.4f}, quantile {ic.get('cov_quant', float('nan')):.4f}.")]
    md += ["", "## Training and resources", "", "| Model | Epochs | Train windows | Train min | Queue PEAK system RAM | "
           "PEAK GPU (GB) |", "|---|---|---|---|---|---|"]
    for job, t in res["training"].items():
        pk = res["queue_peaks"].get(job, [])
        ram = f"{max(p['sys_ram_pct'] for p in pk):.1f}%" if pk else "—"
        gpu = f"{max(p['gpu_gb'] for p in pk):.2f}" if pk else f"{t['max_gpu_gb']:.2f} (in-process)"
        md.append(f"| {job} | {t['epochs']} | {t['n_train_windows']} | {t['train_min']:.1f} | {ram} | {gpu} |")
    other = {j: p for j, p in res["queue_peaks"].items() if j not in res["training"]}
    if other:
        md += ["", "Other jobs (queue PEAK): " + "; ".join(
            f"{j} {max(p['sys_ram_pct'] for p in v):.1f}% / GPU {max(p['gpu_gb'] for p in v):.2f} GB"
            for j, v in other.items())]
    md += ["", f"Pauses and RAM waits ({len(res['pauses'])}):", ""] + [f"- `{ln}`" for ln in res["pauses"]]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    main()
