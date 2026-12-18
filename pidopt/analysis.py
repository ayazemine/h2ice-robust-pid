"""Per-study analysis: statistics, figures and tables for one study.

Tables (<out>/tables, CSV + LaTeX):
  T1  statistics of best cost + Mann-Whitney/Holm + A12 (per controller type)
  T2  controller parameters (MEDIAN run of each method, not the best run)
  T3  time-domain performance per scenario (+ application metrics, averaged over seeds)
  T4  out-of-sample Monte Carlo per scenario (fresh disturbance seeds + random plants,
      controller trim from the NOMINAL model, plant-infeasible scenarios reported separately)
  T4x out-of-distribution Monte Carlo (uncertainty box enlarged by ``mc_spread_ext``)
  T4r out-of-sample cost of ALL runs of every algorithm (Mann-Whitney/Holm vs Proposed)
  T5  margins + open/closed-loop poles at the operating point (implemented Oustaloup filters)
  T5b sampled closed-loop stability over random plants (robust stability)
  T6  ablation  T6b 2^3 factorial effects (main effects + interactions)
  T7  runtime   T8 nominal vs scenario-robust tuning (Holm-corrected)
  T9  hypervolume (FIXED reference point) + IGD+ for NSGA-II vs MOEA/D
  T10-T12 parameters / algorithm settings / bounds
  T13 fixed parameter sets  T14 implementability (slower ZOH controller)
  T15 FE-budget sensitivity (curves)  T15b TRUE budget sensitivity (separate runs)
  T16 cost-weight sensitivity  T17 dt convergence  T18 search-box sensitivity
  T20 Morris elementary effects over ALL uncertain parameters (global sensitivity)
  T21 one-at-a-time parameter sweeps (median + IQR over disturbance seeds)
  T25 scenario table (if the plant declares ``scenario_desc``)
Figures (<out>/figures, PDF + PNG): F1 convergence, F2 box, F3 responses,
  F4 MC violins, F5 Bode/Nyquist, F6 Pareto, F7 ablation, F8 parameter
  sensitivity (median + IQR band), F9 noise (median + IQR band), F10 runtime,
  F11 nominal vs robust, F12 Morris mu*, plus study-specific figures from the
  ``Plant.model_figures`` / ``Plant.scenario_figures`` hooks (e.g. F0, F13).
Every section runs in its own try/except: a failing section is logged in
summary.json["errors"] and the remaining sections (and the cross-study report,
which only needs the T1 data written first) still run.
Expensive controller evaluations (Monte Carlo, all-runs tests, Morris) are
(i) split over ``cfg["analysis_workers"]`` processes by scenario chunks and
(ii) cached in <out>/results/cache/<name>_<fingerprint>.npz, so an interrupted
analysis resumes without recomputation and a re-run with unchanged inputs is
instant.
"""
from __future__ import annotations

import glob
import json
import os
import traceback

import numpy as np
from scipy import stats as st

from . import plotting as P
from .backend import make_backend
from .baselines import lqi_simulate, tune_lqi
from .frequency import linearise, loop_margins, ms_constrained_pid, stability_report
from .moo import hypervolume_2d, igd_plus, knee_point, nondominated_sort
from .objective import objective_parts, scenario_cost
from .optimizers import ALGO_SETTINGS, FACTORIAL
from .runner import load_setup, load_study, out_dir
from .simulate import make_scenarios, refine_scenario, simulate
from .stats import a12, boot_ci, compare_to_reference, describe, holm, interp_curves, paired_to_reference
from .tables import write_table

REF = "Proposed"   # default; overridden per run by cfg["ref_algorithm"] in analyze_study
LINEAR_KINDS = ("PID", "PID2F", "FOPID")


# ----------------------------------------------------------------- loading
def load_group(root, group):
    out = {}
    for f in sorted(glob.glob(os.path.join(root, "results", group, "*.npz"))):
        alg, kind, seed = os.path.basename(f)[:-4].split("__")
        d = dict(np.load(f, allow_pickle=True))
        d["seed"] = int(seed[1:])
        out.setdefault(kind, {}).setdefault(alg, []).append(d)
    for kind in out:
        for alg in out[kind]:
            out[kind][alg].sort(key=lambda d: d["seed"])
    return out


def best_run(runs):
    return min(runs, key=lambda d: float(d["f_best"]))


def median_run(runs):
    """Representative run: the run whose training cost is the (upper) median,
    i.e. the worse of the two middle runs for an even count (conservative).
    Choosing the BEST run would select on training cost and bias every
    out-of-sample comparison in favour of the method with the largest spread."""
    o = sorted(runs, key=lambda d: float(d["f_best"]))
    return o[len(o) // 2]


# -------------------------------------------------------- trace metrics
def step_metrics(t, r, y, events, band_abs, band_rel=0.02):
    ev = sorted(events, key=lambda e: e[0])
    os_l, ts_l, dev_l, rec_l = [], [], [], []
    for i, (te, typ) in enumerate(ev):
        t_next = ev[i + 1][0] if i + 1 < len(ev) else t[-1] + 1e-9
        seg = (t >= te) & (t < t_next)
        if seg.sum() < 3:
            continue
        ts, ys, rs = t[seg], y[seg], r[seg]
        if typ == "ref":
            before = r[t < te]
            r0 = before[-1] if len(before) else rs[0]
            r1 = rs[-1]
            step = r1 - r0
            if abs(step) < 1e-12:
                continue
            os_l.append(100.0 * max(0.0, np.max((ys - r1) * np.sign(step))) / abs(step))
            band = max(band_rel * abs(step), band_abs)
        else:
            dev_l.append(float(np.max(np.abs(ys - rs))))
            band = band_abs
        out = np.abs(ys - rs) > band
        if out[-1]:
            tset = np.nan
        elif out.any():
            tset = ts[np.where(out)[0][-1] + 1] - te
        else:
            tset = 0.0
        (ts_l if typ == "ref" else rec_l).append(tset)
    m = lambda v: float(np.nanmean(v)) if len(v) and not np.all(np.isnan(v)) else np.nan
    mx = lambda v: float(np.max(v)) if len(v) else np.nan
    return {"OS_%": m(os_l), "Ts": m(ts_l), "dist_dev": mx(dev_l), "dist_rec": m(rec_l),
            "unsettled": int(np.sum(np.isnan(ts_l)) + np.sum(np.isnan(rec_l)))}


# ------------------------------------------------------- controller eval
def _split(entry):
    kind, th = entry[0], entry[1]
    opts = entry[2] if len(entry) > 2 else {}
    return kind, th, opts


def eval_controllers(study, ctrls, scen, be, record=False, lqi=None, plant=None):
    """ctrls: label -> (kind, theta[, opts]) with opts {'ff': bool, 'period': s, 'set': {param: value}}.
    kind 'LQI' uses the model-based benchmark (lqi = (tau_i, lin)).
    Returns label -> metrics dict with arrays (K,) [+ traces (T, K)]."""
    pl = plant or study.plant
    out = {}
    groups = {}
    for lab, ent in ctrls.items():
        kind, th, opts = _split(ent)
        key = (kind, bool(opts.get("ff", False)), opts.get("period", study.ctrl_period),
               tuple(sorted(opts.get("set", {}).items())))
        groups.setdefault(key, []).append(lab)
    for (kind, ff, period, setp), labs in groups.items():
        sc = scen.with_params(**dict(setp)) if setp else scen
        if kind == "LQI":
            if lqi is None:
                continue
            for lab in labs:
                m, _ = lqi_simulate(study, sc, be, lqi[0], lqi[1], record=record)
                out[lab] = _unpack(m, 0, record)
            continue
        TH = np.array([_split(ctrls[l])[1] for l in labs], float)
        nc = max(1, 60000 // max(sc.K, 1)) if be.is_torch else max(1, 4096 // max(sc.K, 1))
        for s in range(0, len(labs), nc):
            m = simulate(pl, sc, kind, TH[s:s + nc], be, oust=study.oust, record=record, ff=ff,
                         ctrl_period=period)
            for j, lab in enumerate(labs[s:s + nc]):
                out[lab] = _unpack(m, j, record)
    return out


def _unpack(m, j, record):
    d = {k: (v[j] if isinstance(v, np.ndarray) and v.ndim == 2 else v) for k, v in m.items() if k != "traces"}
    if record:
        d["traces"] = {k: (v[:, j, :] if isinstance(v, np.ndarray) and v.ndim == 3 else v)
                       for k, v in m["traces"].items()}
    return d


def _J(study, m, norm):
    mm = {k: (np.atleast_2d(v) if isinstance(v, np.ndarray) else v) for k, v in m.items() if k != "traces"}
    return scenario_cost(study, mm, norm)[0]


def _has_ff(pl, sc):
    be = make_backend("numpy")
    w0 = {k: be.asarray(v[0][:1]) for k, v in sc.w.items()}
    p0 = {k: be.asarray(v[:1]) for k, v in sc.params.items()}
    try:
        return pl.feedforward(be, w0, p0, float(sc.r[0])) is not None
    except Exception:  # noqa: BLE001
        return False


def _seed_of(cfg, scn, train_scenario):
    return cfg["train_seed"] if scn == train_scenario else cfg["train_seed"] + 17


# ------------------------------------------ parallel + cached evaluation
def _eval_chunk(folder, ctrls, scen, lqi, record):
    """Worker entry: evaluate all controllers on one chunk of scenarios (NumPy)."""
    study = load_study(folder)
    be = make_backend("numpy")
    return eval_controllers(study, ctrls, scen, be, record=record, lqi=lqi)


def eval_controllers_par(study, ctrls, scen, be, workers=1, lqi=None, record=False):
    """``eval_controllers`` split over ``workers`` processes by SCENARIO chunks
    (every worker evaluates every controller on a slice of the K scenarios, so
    the per-label metric arrays are simply concatenated). Falls back to the
    serial path for small K, torch backends or recorded traces."""
    workers = int(workers or 1)
    if workers <= 1 or scen.K < 2 * workers or getattr(be, "is_torch", False) or record:
        return eval_controllers(study, ctrls, scen, be, record=record, lqi=lqi)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    chunks = np.array_split(np.arange(scen.K), min(workers, scen.K))
    n = len(chunks)
    with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn")) as ex:
        parts = list(ex.map(_eval_chunk, [study.folder] * n, [ctrls] * n, [scen.subset(c) for c in chunks],
                            [lqi] * n, [False] * n))
    out = {}
    for lab in parts[0]:
        d = {}
        for k, v in parts[0][lab].items():
            if isinstance(v, np.ndarray) and v.ndim >= 1:
                d[k] = np.concatenate([p[lab][k] for p in parts], axis=0)
            else:
                d[k] = v
        out[lab] = d
    return out


def _fingerprint(*objs):
    import hashlib
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.round(10).tolist()
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in sorted(o.items(), key=lambda kv: str(kv[0]))}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    s = json.dumps(conv(objs), sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:10]


def _scen_key(sc):
    return {"name": sc.name, "K": int(sc.K), "meta": {k: v for k, v in sc.meta.items()},
            "params": {k: float(np.sum(v)) for k, v in sc.params.items()}}


def cached_eval(root, name, ctrls, scen, fn):
    """Evaluate ``fn()`` (label -> metrics dict) once; cache keyed by the controller
    set and the scenario set so an interrupted analysis resumes and unchanged
    inputs are never re-simulated."""
    fp = _fingerprint({l: (e[0], list(e[1]), e[2] if len(e) > 2 else {}) for l, e in ctrls.items()}, _scen_key(scen))
    cdir = os.path.join(root, "results", "cache")
    path = os.path.join(cdir, f"{name}_{fp}.npz")
    if os.path.exists(path):
        try:
            return np.load(path, allow_pickle=True)["data"].item()
        except Exception:  # noqa: BLE001
            pass
    out = fn()
    os.makedirs(cdir, exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "wb") as fh:
        np.savez(fh, data=np.array(out, dtype=object))
    os.replace(tmp, path)
    return out


def _same_disturbance(sc):
    """Give every scenario of the set the disturbance realisation of column 0
    (parameter-only sweeps: Morris, OAT)."""
    sc.w = {k: (np.repeat(v[:, :1], sc.K, axis=1) if v.shape[1] == sc.K else v) for k, v in sc.w.items()}
    if sc.noise is not None:
        sc.noise = np.repeat(sc.noise[:, :1], sc.K, axis=1)
    return sc


def morris_design(d, r, levels, rng):
    """Morris (1991) trajectories in the unit hypercube: r trajectories x (d+1)
    points, grid with ``levels`` levels, step delta = levels / (2 (levels - 1)).
    Returns X (r(d+1), d), the trajectory index, the perturbed parameter index
    (-1 for the base point) and the signed step."""
    p = int(levels)
    delta = p / (2.0 * (p - 1))
    grid = np.arange(0, p // 2) / (p - 1)           # start levels that keep x + delta <= 1
    X, traj, pidx, sgn = [], [], [], []
    for t in range(r):
        x = rng.choice(grid, d)
        sign = rng.choice([-1.0, 1.0], d)
        x = np.where(sign < 0, x + delta, x)         # start high when stepping down
        order = rng.permutation(d)
        X.append(x.copy()); traj.append(t); pidx.append(-1); sgn.append(0.0)
        for i in order:
            x = x.copy()
            x[i] = x[i] + sign[i] * delta
            X.append(x.copy()); traj.append(t); pidx.append(int(i)); sgn.append(float(sign[i]))
    return np.array(X), np.array(traj), np.array(pidx), np.array(sgn), delta


def factorial_effects(data, n_boot=2000, seed=0):
    """2^3 factorial effects on y = log10(best cost): main effects of OBL, Levy,
    PS and their interactions (difference of means between the +1 and -1 halves
    of the contrast), with percentile bootstrap CIs (runs resampled per cell).
    Negative effect = the factor (or interaction) LOWERS the cost."""
    cells = {FACTORIAL[a]: np.log10(np.maximum(np.asarray(v, float), 1e-300)) for a, v in data.items()
             if a in FACTORIAL}
    if len(cells) < 8:
        return []
    names = ["OBL", "Levy", "PS"]
    terms = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
    keys = sorted(cells)
    sgn = {t: np.array([np.prod([1 if k[i] else -1 for i in t]) for k in keys]) for t in terms}

    def eff(means):
        return {t: float(np.mean(means[sgn[t] > 0]) - np.mean(means[sgn[t] < 0])) for t in terms}

    base = eff(np.array([cells[k].mean() for k in keys]))
    rng = np.random.default_rng(seed)
    boot = {t: [] for t in terms}
    for _ in range(n_boot):
        mb = np.array([rng.choice(cells[k], len(cells[k])).mean() for k in keys])
        for t, v in eff(mb).items():
            boot[t].append(v)
    rows = []
    for t in terms:
        lo, hi = np.percentile(boot[t], [2.5, 97.5])
        rows.append({"Term": " x ".join(names[i] for i in t), "Effect on log10 cost": base[t],
                     "95% CI low": float(lo), "95% CI high": float(hi),
                     "Significant": "yes" if (lo > 0 or hi < 0) else "no"})
    return rows


# ------------------------------------------------------------------ main
def analyze_study(folder, device, cfg):
    global REF
    REF = cfg.get("ref_algorithm", REF)
    P.HIGHLIGHT = REF
    P.setup_style()
    study = load_study(folder)
    pl = study.plant
    root = out_dir(study.folder, cfg)
    setup = load_setup(root)
    norm = setup["norm"]
    FIG = os.path.join(root, "figures")
    TAB = os.path.join(root, "tables")
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    be_np = make_backend("numpy")
    be = make_backend(device)
    NW = int(cfg.get("analysis_workers", 1))   # processes for the heavy (Monte Carlo) evaluations

    def ev_par(ctrls_, scen_, name, lqi_=None):
        """Parallel + cached evaluation (see module docstring)."""
        return cached_eval(root, name, ctrls_, scen_,
                           lambda: eval_controllers_par(study, ctrls_, scen_, be, workers=NW, lqi=lqi_))

    summary = {"study": study.key, "title": study.title, "fitness": {}, "runs": {}, "errors": {},
               "representative_run": "median (upper)"}
    summary_path = os.path.join(root, "results", "summary.json")

    def write_summary():
        tmp = summary_path + ".part"
        with open(tmp, "w") as f:
            json.dump(summary, f, indent=2, default=float)
        os.replace(tmp, summary_path)

    def section(name, fn):
        try:
            fn()
        except Exception:  # noqa: BLE001
            msg = traceback.format_exc()
            summary["errors"][name] = msg
            print(f"[warn] {study.key}: section {name} failed:\n{msg}", flush=True)
        write_summary()

    nominal = load_group(root, "nominal")
    robust = load_group(root, "robust")
    ablation = load_group(root, "ablation")
    S = {}   # shared state between sections

    # ---------------------------------------- T1/F1/F2/T7/T15 statistics
    def sec_T1():
        budget_rows = []
        for kind, algs in nominal.items():
            data = {a: np.array([float(d["f_best"]) for d in runs]) for a, runs in algs.items()}
            order = [a for a in cfg["algorithms"] if a in data] or sorted(data)
            rows = []
            cmp = ({c["algorithm"]: c for c in compare_to_reference({a: data[a] for a in order}, REF)}
                   if REF in data and len(order) > 1 else {})
            means = {a: data[a].mean() for a in order}
            rank_order = sorted(order, key=lambda a: means[a])
            for a in order:
                ds = describe(data[a])
                row = {"Algorithm": a, **{k.capitalize(): v for k, v in ds.items()}, "Rank": rank_order.index(a) + 1}
                if a in cmp:
                    row.update({"p (Holm)": cmp[a]["p_holm"], "A12": cmp[a]["A12"], "+/=/-": cmp[a]["sign"]})
                else:
                    row.update({"p (Holm)": "--", "A12": "--", "+/=/-": "ref"})
                rows.append(row)
            write_table(rows, ["Algorithm", "Mean", "Std", "Best", "Median", "Worst", "Rank", "p (Holm)", "A12", "+/=/-"],
                        os.path.join(TAB, f"T1_stats_{kind}"),
                        caption=f"{study.title}: best training cost over {len(data[order[0]])} independent runs ({kind}). "
                                f"+/=/-: {REF} significantly better/equal/worse (Mann-Whitney U, Holm, $\\alpha$=0.05).",
                        label=f"tab:{study.key}_stats_{kind}", bold_min_cols=("Mean", "Std", "Best", "Median", "Worst"))
            if kind in cfg["kinds"]:
                summary["fitness"][kind] = {a: float(means[a]) for a in order}
                # per-run costs (common random numbers: run i of every algorithm uses seed i)
                summary["runs"][kind] = {a: {str(int(d["seed"])): float(d["f_best"]) for d in algs[a]} for a in order}
            write_summary()   # the cross-study report needs only this part
            max_fes = max(int(d["fes"]) for runs in algs.values() for d in runs)
            grid = np.linspace(1, max_fes, 300)
            curves = {a: interp_curves([(d["curve_fes"], d["curve_f"]) for d in algs[a]], grid) for a in order}
            P.convergence(curves, grid, os.path.join(FIG, f"F1_convergence_{kind}"), title=kind)
            spread = max(np.max(v) for v in data.values()) / max(min(np.min(v) for v in data.values()), 1e-12)
            P.boxplot({a: data[a] for a in order}, os.path.join(FIG, f"F2_box_{kind}"), ylabel="Best cost",
                      title=kind, logy=spread > 30)
            rt = [{"Algorithm": a, "Mean time (s)": float(np.mean([float(d["runtime"]) for d in algs[a]])),
                   "Std (s)": float(np.std([float(d["runtime"]) for d in algs[a]])),
                   "Simulations": float(np.mean([float(d["n_sims"]) for d in algs[a]])),
                   "Device": ",".join(sorted({str(d.get("device", "")) for d in algs[a]}))} for a in order]
            write_table(rt, ["Algorithm", "Mean time (s)", "Std (s)", "Simulations", "Device"],
                        os.path.join(TAB, f"T7_runtime_{kind}"),
                        caption=f"{study.title}: wall-clock time per run ({kind}).",
                        label=f"tab:{study.key}_rt_{kind}")
            P.bars({r["Algorithm"]: r["Mean time (s)"] for r in rt}, os.path.join(FIG, f"F10_runtime_{kind}"),
                   "Time per run (s)")
            for a in order:   # FE-budget sensitivity read from the convergence curves (no extra runs)
                row = {"Type": kind, "Algorithm": a}
                for frac in (0.25, 0.5, 1.0):
                    gi = min(len(grid) - 1, int(round(frac * (len(grid) - 1))))
                    row[f"median @{int(frac * 100)}% FEs"] = float(np.nanmedian(curves[a][:, gi]))
                budget_rows.append(row)
        if budget_rows:
            write_table(budget_rows, ["Type", "Algorithm", "median @25% FEs", "median @50% FEs", "median @100% FEs"],
                        os.path.join(TAB, "T15_budget"), caption=f"{study.title}: sensitivity to the FE budget.",
                        label=f"tab:{study.key}_budget",
                        bold_min_cols=("median @25% FEs", "median @50% FEs", "median @100% FEs"))

    section("T1", sec_T1)

    # -------------------------------------------------- controller set (core)
    ctrls = {}
    if setup.get("ZN"):
        ctrls["ZN"] = ("PID", setup["ZN"])
    if setup.get("TL"):
        ctrls["TL"] = ("PID", setup["TL"])
    for nm, th in setup.get("industry", {}).items():
        ctrls[nm] = ("PID", th)
    for nm, ent in study.domain_baselines.items():
        ctrls[nm] = ent
    for kind, algs in nominal.items():
        for a, runs in algs.items():
            ctrls[f"{a}-{kind}"] = (kind, median_run(runs)["x_best"].tolist())
    for kind, algs in robust.items():
        for a, runs in algs.items():
            ctrls[f"{a}-{kind}-R"] = (kind, median_run(runs)["x_best"].tolist())
    sc_nom = make_scenarios(pl, study.train_scenario, K=1, seed=cfg["train_seed"], uncertain=False)
    lin, lqi = None, None
    try:
        lin = linearise(pl, sc_nom)
        tau_i = tune_lqi(study, sc_nom, lin, norm, be_np)
        if tau_i is not None:
            lqi = (tau_i, lin)
            ctrls["LQI (full state)"] = ("LQI", [tau_i])
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] {study.key}: linearisation/LQI failed: {exc}")
    if lin is not None and "PID" in setup["bounds"]:
        try:
            th = ms_constrained_pid(pl, lin, setup["bounds"]["PID"]["lb"], setup["bounds"]["PID"]["ub"], pl.Tf)
            if th is not None:
                ctrls["MIGO (Ms<=1.4)"] = ("PID", th)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] {study.key}: Ms-constrained baseline failed: {exc}")
    use_ff = _has_ff(pl, sc_nom)
    if use_ff:
        for base in ("TL", f"{REF}-PID", f"{REF}-PID-R"):
            if base in ctrls:
                ctrls[f"{base}+FF"] = (ctrls[base][0], ctrls[base][1], {"ff": True})
    best_comp = {}
    for kind, fit in summary["fitness"].items():
        comp = {a: v for a, v in fit.items() if a != REF}
        if comp:
            best_comp[kind] = min(comp, key=comp.get)
    subset = [l for l in ["ZN", "TL", *study.industry.keys(), "MIGO (Ms<=1.4)", *study.domain_baselines.keys()]
              if l in ctrls]
    if "PID" in best_comp:
        subset.append(f"{best_comp['PID']}-PID")
    subset += [l for l in [f"{REF}-PID", f"{REF}-PID2F", f"{REF}-FOPID", f"{REF}-PID-R", f"{REF}-FOPID-R",
                           f"{REF}-PID2F-R", f"{REF}-PID+FF", *[f"{REF}-{k}" for k in study.extra_kinds],
                           "LQI (full state)"]
               if l in ctrls]
    subset = list(dict.fromkeys(subset))
    sub = {l: ctrls[l] for l in subset}
    gain_ctrls = {l: e for l, e in ctrls.items() if _split(e)[0] in LINEAR_KINDS}
    dt_c = study.ctrl_period or pl.dt

    # ------------------------------------------------------ T2 gains
    def sec_T2():
        rows = []
        for l, ent in ctrls.items():
            k, th, opts = _split(ent)
            if k == "LQI":
                rows.append({"Controller": l, "Type": "LQI", "Kp": f"tau_i={th[0]:.4g} s"})
                continue
            tag = k + ("+FF" if opts.get("ff") else "") + ("".join(f" {a}={b:g}" for a, b in opts.get("set", {}).items()))
            if k not in LINEAR_KINDS:   # plant-specific structure (cascade, rod programme): raw parameters
                rows.append({"Controller": l, "Type": tag, "Other": str(np.round(np.asarray(th, float), 6).tolist())})
                continue
            row = {"Controller": l, "Type": tag, "Kp": th[0], "Ki": th[1], "Kd": th[2]}
            if k == "FOPID":
                row.update({"lambda": th[3], "mu": th[4]})
            elif k == "PID2F":
                row.update({"Tf": th[3], "b": th[4]})
            rows.append(row)
        write_table(rows, ["Controller", "Type", "Kp", "Ki", "Kd", "lambda", "mu", "Tf", "b", "Other"],
                    os.path.join(TAB, "T2_gains"),
                    caption=f"{study.title}: controller parameters (MEDIAN run of each method by training cost).",
                    label=f"tab:{study.key}_gains")

    section("T2", sec_T2)

    # ----------------------------------------- T3/F3 scenario responses
    def sec_T3():
        nseed = max(1, int(study.trace_seeds))
        for scn in [study.train_scenario] + list(study.test_scenarios):
            sc = make_scenarios(pl, scn, K=nseed, seed=_seed_of(cfg, scn, study.train_scenario), uncertain=False,
                                check_traj=True)
            infeas = int((~sc.valid).sum())
            if infeas:
                print(f"[warn] {study.key}: nominal plant cannot follow scenario '{scn}' "
                      f"({infeas}/{nseed} seeds) within the actuator range", flush=True)
            res = eval_controllers(study, ctrls, sc, be_np, record=True, lqi=lqi)
            rows, cols_extra = [], []
            for l, m in res.items():
                tr = m["traces"]
                sms = [step_metrics(tr["t"], tr["r"], tr["y"][:, k], sc.events, getattr(pl, "y_band", 0.0))
                       for k in range(nseed)]
                sm = {key: float(np.nanmean([d[key] for d in sms])) if any(np.isfinite(d[key]) for d in sms) else np.nan
                      for key in sms[0]}
                row = {"Controller": l, "ITAE": float(np.mean(m["itae"])), "IAE": float(np.mean(m["iae"])),
                       "ISE": float(np.mean(m["ise"])), "OS (%)": sm["OS_%"], "Ts (s)": sm["Ts"],
                       "Max dev.": sm["dist_dev"], "Rec. (s)": sm["dist_rec"], "TV(u)": float(np.mean(m["tv"])),
                       pl.extra_label: float(np.mean(m["extra"])), "Viol.": float(np.mean(m["viol"])),
                       "J": float(np.mean(_J(study, m, norm))), "Failed": int(np.sum(m["failed"]))}
                apps = [pl.trace_metrics({kk: (v[:, k] if isinstance(v, np.ndarray) and v.ndim == 2 else v)
                                          for kk, v in tr.items()}, tr["t"]) for k in range(nseed)]
                app = pl.combine_trace_metrics(apps) if nseed > 1 else apps[0]
                for k2, v2 in app.items():
                    row[k2] = v2
                    if k2 not in cols_extra:
                        cols_extra.append(k2)
                rows.append(row)
            seeds_txt = f" averaged over {nseed} disturbance seeds" if nseed > 1 else ""
            write_table(rows, ["Controller", "ITAE", "IAE", "ISE", "OS (%)", "Ts (s)", "Max dev.", "Rec. (s)", "TV(u)",
                               pl.extra_label, "Viol.", "J", "Failed"] + cols_extra,
                        os.path.join(TAB, f"T3_performance_{scn}"),
                        caption=f"{study.title}: closed-loop performance, scenario '{scn}' (nominal plant{seeds_txt})."
                                + (" WARNING: the nominal plant cannot follow this scenario within the actuator range."
                                   if infeas else ""),
                        label=f"tab:{study.key}_perf_{scn}", bold_min_cols=("ITAE", "IAE", "ISE", "TV(u)", "J"))
            traces = {}
            for l in subset:
                if l in res:
                    tr = res[l]["traces"]
                    traces[l] = {"t": tr["t"], "r": tr["r"], "y": tr["y"][:, 0], "u": tr["u"][:, 0],
                                 **{nm: tr[nm][:, 0] for nm, _ in getattr(pl, "plot_vars", []) if nm in tr}}
            if traces:
                P.responses(traces, os.path.join(FIG, f"F3_response_{scn}"), pl.y_label, pl.u_label,
                            getattr(pl, "plot_vars", []), title=f"Scenario: {scn}")
            try:   # study-specific figures (e.g. delivered vs requested frequency response)
                pl.scenario_figures({l: res[l]["traces"] for l in subset if l in res}, scn, FIG)
            except Exception:  # noqa: BLE001
                summary["errors"][f"F_app_{scn}"] = traceback.format_exc()
                print(f"[warn] {study.key}: application figure for '{scn}' failed", flush=True)

    section("T3", sec_T3)
    section("F0", lambda: pl.model_figures(FIG))

    # --------------------------------------------- T4/F4 Monte Carlo
    def _mc_table(mc, tag, caption_extra=""):
        valid = mc.valid
        n_inf_trim = int((~mc.eq_ok).sum())
        n_inf_traj = int((mc.eq_ok & ~mc.traj_ok).sum())
        if valid.sum() == 0:
            print(f"[warn] {study.key}: Monte Carlo '{tag}' has no feasible plant - table skipped", flush=True)
            return None
        resmc = ev_par(ctrls, mc.subset(np.where(valid)[0]), f"T4{tag}", lqi)
        rows, vd, Jall = [], {}, {}
        for l, m in resmc.items():
            J = _J(study, m, norm)
            Jall[l] = J
            lo, hi = boot_ci(J, np.median)
            rows.append({"Controller": l, "Mean J": float(J.mean()), "Std J": float(J.std()),
                         "Median J": float(np.median(J)), "Median CI95": f"[{lo:.3g}, {hi:.3g}]",
                         "P95 J": float(np.percentile(J, 95)),
                         "Max J": float(J.max()), "Fail (%)": 100.0 * float(m["failed"].mean()),
                         "Viol. (%)": 100.0 * float((m["viol"] > 1e-9).mean())})
            if l in sub:
                vd[l] = J
        # paired comparison (same random plants for every controller): Wilcoxon signed-rank
        # vs the proposed PID, Holm over all other controllers, A12 effect size
        ref_lab = next((l for l in (f"{REF}-PID", f"{REF}-PID-R", f"{REF}-FOPID") if l in Jall), None)
        if ref_lab is not None and len(Jall) > 1:
            cmp = {c["algorithm"]: c for c in paired_to_reference(Jall, ref_lab)}
            for r in rows:
                c = cmp.get(r["Controller"])
                r["p vs ref (Holm)"] = c["p_holm"] if c else "--"
                r["A12"] = c["A12"] if c else "--"
                r["+/=/-"] = c["sign"] if c else "ref"
        else:
            ref_lab = "--"
        write_table(rows, ["Controller", "Mean J", "Std J", "Median J", "Median CI95", "P95 J", "Max J", "Fail (%)",
                           "Viol. (%)", "p vs ref (Holm)", "A12", "+/=/-"],
                    os.path.join(TAB, f"T4{tag}"),
                    caption=f"{study.title}: {caption_extra}{int(valid.sum())} random plants with fresh disturbance "
                            f"seeds; controller trim bias from the NOMINAL model ({study.ctrl_init}); "
                            f"{n_inf_trim} plants without trim and {n_inf_traj} plants that cannot follow the scenario "
                            "within the actuator range (plant-infeasible) are excluded and reported here, not charged "
                            "to the controllers. Median CI95: percentile bootstrap. +/=/-: reference controller "
                            f"'{ref_lab}' significantly better/equal/worse (paired Wilcoxon signed-rank on the same "
                            "plants, Holm, alpha=0.05); A12 = P(ref < other).",
                    label=f"tab:{study.key}_mc{tag}",
                    bold_min_cols=("Mean J", "Std J", "Median J", "P95 J", "Max J", "Fail (%)"))
        if vd:
            P.violin(vd, os.path.join(FIG, f"F4{tag}"), "cost J (out-of-sample)")
        return {r["Controller"]: r for r in rows}, n_inf_trim, n_inf_traj

    def sec_T4():
        mc_scen = study.mc_scenarios or ([study.train_scenario] + list(study.test_scenarios))
        for si, scn in enumerate(mc_scen):
            mc = make_scenarios(pl, scn, K=cfg["n_mc"], seed=cfg["mc_seed"] + 1000 * si, uncertain=True,
                                include_nominal=False, ctrl_init=study.ctrl_init, check_traj=True)
            if scn == study.train_scenario:
                S["mc_train"] = mc
            S.setdefault("mc", {})[scn] = mc
            out = _mc_table(mc, f"_montecarlo_{scn}", f"out-of-sample Monte Carlo on '{scn}' "
                            f"({'training profile, unseen seeds and plants' if scn == study.train_scenario else 'UNSEEN profile'}): ")
            if out:
                summary.setdefault("mc", {})[scn] = {"rows": out[0], "infeasible_trim": out[1],
                                                     "infeasible_trajectory": out[2]}
        # out-of-distribution: uncertainty box enlarged (not seen in training)
        spread = cfg.get("mc_spread_ext", 1.3)
        for si, scn in enumerate([study.train_scenario] + [s for s in mc_scen if s != study.train_scenario][:1]):
            mc = make_scenarios(pl, scn, K=cfg["n_mc"], seed=cfg["mc_seed"] + 50000 + 1000 * si, uncertain=True,
                                include_nominal=False, spread=spread, ctrl_init=study.ctrl_init, check_traj=True)
            out = _mc_table(mc, f"x_montecarlo_ood_{scn}",
                            f"OUT-OF-DISTRIBUTION Monte Carlo on '{scn}', uncertainty box x{spread:g} around nominal: ")
            if out:
                summary.setdefault("mc_ood", {})[scn] = {"rows": out[0], "infeasible_trim": out[1],
                                                         "infeasible_trajectory": out[2]}

    section("T4", sec_T4)

    # ---------------- T4r out-of-sample cost of ALL runs of every algorithm
    def sec_T4r():
        mc = S.get("mc_train")
        if mc is None:
            return
        n_sub = min(cfg.get("n_mc_allruns", 100), cfg["n_mc"])
        mc_s = mc.subset(np.where(mc.valid)[0][:n_sub])
        rows = []
        for kind, algs in nominal.items():
            vals = {}
            for a, runs in algs.items():
                cc = {f"r{i}": (kind, d["x_best"].tolist()) for i, d in enumerate(runs)}
                rr = ev_par(cc, mc_s, f"T4r_{kind}_{a}")
                vals[a] = np.array([float(np.mean(_J(study, rr[k], norm))) for k in cc])
            order = [a for a in cfg["algorithms"] if a in vals] + [a for a in vals if a not in cfg["algorithms"]]
            cmp = ({c["algorithm"]: c for c in compare_to_reference({a: vals[a] for a in order}, REF)}
                   if REF in vals and len(order) > 1 else {})
            for a in order:
                ds = describe(vals[a])
                rows.append({"Type": kind, "Algorithm": a, "Mean": ds["mean"], "Median": ds["median"],
                             "Worst": ds["worst"], "p (Holm)": cmp.get(a, {}).get("p_holm", "--"),
                             "A12": cmp.get(a, {}).get("A12", "--"), "+/=/-": cmp.get(a, {}).get("sign", "ref")})
        if rows:
            write_table(rows, ["Type", "Algorithm", "Mean", "Median", "Worst", "p (Holm)", "A12", "+/=/-"],
                        os.path.join(TAB, "T4r_outofsample_allruns"),
                        caption=f"{study.title}: out-of-sample mean cost of the solutions of ALL runs "
                                f"({len(mc_s.u_eq)} random plants, unseen seeds); Mann-Whitney U vs {REF}, Holm.",
                        label=f"tab:{study.key}_allruns", bold_min_cols=("Mean", "Median", "Worst"))

    section("T4r", sec_T4r)

    # ------------------------------ T8/F11 nominal vs robust tuning (all runs)
    def sec_T8():
        mc = S.get("mc_train")
        if mc is None:
            return
        n_sub = min(200, cfg["n_mc"])
        mc_s = mc.subset(np.where(mc.valid)[0][:n_sub])
        rows, box = [], {}
        for kind in robust:
            for a in robust[kind]:
                if a not in nominal.get(kind, {}):
                    continue
                vals = {}
                for grp, src in (("nominal", nominal), ("robust", robust)):
                    TH = np.array([d["x_best"] for d in src[kind][a]])
                    cc = {f"{grp}{i}": (kind, th.tolist()) for i, th in enumerate(TH)}
                    rr = ev_par(cc, mc_s, f"T8_{grp}_{kind}_{a}")
                    vals[grp] = np.array([_J(study, rr[k], norm).mean() for k in cc])
                p = (st.mannwhitneyu(vals["robust"], vals["nominal"], alternative="less").pvalue
                     if len(vals["robust"]) > 1 and len(vals["nominal"]) > 1 else np.nan)
                rows.append({"Method": f"{a}-{kind}", "Nominal-tuned mean": vals["nominal"].mean(),
                             "Robust-tuned mean": vals["robust"].mean(), "Nominal P95": np.percentile(vals["nominal"], 95),
                             "Robust P95": np.percentile(vals["robust"], 95), "p (robust<nominal)": p,
                             "A12 (robust<nominal)": a12(vals["robust"], vals["nominal"])})
                box[f"{a}-{kind}\nnominal"] = vals["nominal"]
                box[f"{a}-{kind}\nrobust"] = vals["robust"]
        if rows:
            ps = np.array([r["p (robust<nominal)"] for r in rows], float)
            ok = np.isfinite(ps)
            adj = np.full(len(ps), np.nan)
            if ok.any():
                adj[ok] = holm(ps[ok])
            for r, pa in zip(rows, adj):
                r["p (Holm)"] = pa
            write_table(rows, ["Method", "Nominal-tuned mean", "Robust-tuned mean", "Nominal P95", "Robust P95",
                               "p (robust<nominal)", "p (Holm)", "A12 (robust<nominal)"],
                        os.path.join(TAB, "T8_nominal_vs_robust"),
                        caption=f"{study.title}: out-of-sample cost of the solutions of all runs, nominal vs "
                                "scenario-robust tuning (one-sided Mann-Whitney U, Holm-corrected over all rows; "
                                "A12 = P(robust < nominal)). Note: robust training and this test sample the same "
                                "uncertainty box; see T4x for the enlarged box.",
                        label=f"tab:{study.key}_rob")
            P.boxplot(box, os.path.join(FIG, "F11_nominal_vs_robust"), ylabel="Out-of-sample mean J")

    section("T8", sec_T8)

    # ------------------------------------------- T5/T5b/F5 margins & poles
    def sec_T5():
        if lin is None:
            return
        rows, mg = [], {}
        for l, ent in gain_ctrls.items():
            k, th, opts = _split(ent)
            m = loop_margins(pl, lin, k, np.asarray(th), pl.Tf, oust=study.oust, dt_c=dt_c)
            sr = stability_report(pl, lin, k, th, pl.Tf, study.oust, dt_c=dt_c)
            rows.append({"Controller": l, "GM (dB)": m["GM_dB"], "PM (deg)": m["PM"], "Ms": m["Ms"], "Mt": m["Mt"],
                         "wc (rad/s)": m["wc"], "OL unst.": sr["OL unstable poles"],
                         "max Re(CL)": sr["max Re(CL pole)"], "CL stable": "yes" if sr["CL stable"] else "NO"})
            if l in sub and not opts:
                mg[l] = m
        write_table(rows, ["Controller", "GM (dB)", "PM (deg)", "Ms", "Mt", "wc (rad/s)", "OL unst.", "max Re(CL)",
                           "CL stable"], os.path.join(TAB, "T5_margins"),
                    caption=f"{study.title}: loop margins at the operating point and closed-loop poles. Both use the "
                            "IMPLEMENTED Oustaloup filters for FOPID (exact delay in the frequency response, Pade(3) "
                            "for the poles). For open-loop unstable plants stability is judged from the closed-loop "
                            "poles, not from GM/PM.",
                    label=f"tab:{study.key}_margins")
        if mg:
            P.bode_nyquist(mg, os.path.join(FIG, "F5_bode_nyquist"))
        np.savez(os.path.join(TAB, "linearisation.npz"), **{k: np.asarray(v) for k, v in lin.items()})

    section("T5", sec_T5)

    def sec_T5b():
        mc = S.get("mc_train")
        if mc is None:
            return
        idx = np.where(mc.valid)[0][:cfg["n_stab_samples"]]
        lins = []
        for kk in idx:
            try:
                lins.append(linearise(pl, mc, int(kk)))
            except Exception:  # noqa: BLE001
                pass
        rows = []
        for l, ent in sub.items():
            k, th, opts = _split(ent)
            if k not in LINEAR_KINDS or opts or not lins:
                continue
            stab = [stability_report(pl, li, k, th, pl.Tf, study.oust, dt_c=dt_c)["CL stable"] for li in lins]
            Ms = [loop_margins(pl, li, k, np.asarray(th), pl.Tf, oust=study.oust, dt_c=dt_c)["Ms"] for li in lins]
            rows.append({"Controller": l, "Stable (%)": 100.0 * np.mean(stab), "Ms median": float(np.median(Ms)),
                         "Ms max": float(np.max(Ms)), "Plants": len(lins)})
        if rows:
            write_table(rows, ["Controller", "Stable (%)", "Ms median", "Ms max", "Plants"],
                        os.path.join(TAB, "T5b_robust_stability"),
                        caption=f"{study.title}: closed-loop stability and sensitivity peak over random plants "
                                "linearised at their own operating points.", label=f"tab:{study.key}_rstab")

    section("T5b", sec_T5b)

    # ---------------------------------------------- T9/F6 Pareto
    def sec_T9():
        mo = load_group(root, "mo")
        bi_names = {"itae": "ITAE (norm.)", "tv": "TV(u) (norm.)", "extra": pl.extra_label + " (norm.)",
                    "iae": "IAE (norm.)", "ise": "ISE (norm.)"}
        ref = np.asarray(study.hv_ref, float)   # FIXED reference point (1 = TL baseline in each objective)
        for kind, algs in mo.items():
            allF = {a: [d["F"][d["front"].astype(bool)] for d in runs] for a, runs in algs.items()}
            pts = np.vstack([f for fl in allF.values() for f in fl])
            rank, _ = nondominated_sort(pts)
            Zref = pts[rank == 0]                       # pooled reference front for IGD+
            hv = {a: np.array([hypervolume_2d(f, ref) for f in fl]) for a, fl in allF.items()}
            ig = {a: np.array([igd_plus(f, Zref) for f in fl]) for a, fl in allF.items()}
            inside = pts[np.all(pts < ref, axis=1)]
            rho = st.spearmanr(inside[:, 0], inside[:, 1]).correlation if len(inside) > 2 else np.nan
            rows = []
            for a in hv:
                row = {"Algorithm": a, "Runs": len(hv[a]), "HV mean": hv[a].mean(), "HV std": hv[a].std(),
                       "IGD+ mean": float(np.nanmean(ig[a])), "IGD+ std": float(np.nanstd(ig[a])),
                       "Spearman(f1,f2)": rho}
                if a != "NSGA-II" and "NSGA-II" in hv and len(hv[a]) > 1 and len(hv["NSGA-II"]) > 1:
                    p_hv = st.mannwhitneyu(hv[a], hv["NSGA-II"]).pvalue
                    p_ig = st.mannwhitneyu(ig[a], ig["NSGA-II"]).pvalue
                    row["p HV vs NSGA-II (Holm)"], row["p IGD+ vs NSGA-II (Holm)"] = holm([p_hv, p_ig])
                    row["A12 HV"] = a12(hv["NSGA-II"], hv[a])   # HV: larger is better -> P(NSGA-II < a)
                    row["A12 IGD+"] = a12(ig[a], ig["NSGA-II"])  # IGD+: smaller is better -> P(a < NSGA-II)
                rows.append(row)
            write_table(rows, ["Algorithm", "Runs", "HV mean", "HV std", "IGD+ mean", "IGD+ std",
                               "p HV vs NSGA-II (Holm)", "p IGD+ vs NSGA-II (Holm)", "A12 HV", "A12 IGD+",
                               "Spearman(f1,f2)"],
                        os.path.join(TAB, f"T9_hypervolume_{kind}"),
                        caption=f"{study.title}: hypervolume with the FIXED reference point {tuple(ref.tolist())} "
                                "(objectives normalised by the Tyreus-Luyben loop) and IGD+ w.r.t. the pooled "
                                f"non-dominated front ({kind}); BOTH algorithms return an external non-dominated "
                                "archive of all evaluated points (same size cap). Mann-Whitney U, Holm over the two "
                                "metrics; A12 HV = P(HV_a > HV_NSGA-II), A12 IGD+ = P(IGD+_a < IGD+_NSGA-II). "
                                "Spearman correlation of the two objectives (degeneracy check).",
                        label=f"tab:{study.key}_hv_{kind}")
            cap = 10.0
            shown = pts[np.all(pts < cap, axis=1)]
            if len(shown) < 3:
                continue
            r2, _ = nondominated_sort(shown)
            front = shown[r2 == 0]
            kn = front[knee_point(front)]
            so_pts = {}
            for l, ent in sub.items():
                k, th, opts = _split(ent)
                if k == "LQI" or opts:
                    continue
                mm = simulate(pl, sc_nom, k, np.array([th]), be_np, oust=study.oust, ctrl_period=study.ctrl_period)
                parts = objective_parts(study, mm, norm)
                a_, b_ = study.mo_objectives
                so_pts[l] = (float(parts[a_][0, 0]), float(parts[b_][0, 0]))
            so_pts = {l: v for l, v in so_pts.items() if v[0] < cap and v[1] < cap}
            P.pareto(front, os.path.join(FIG, f"F6_pareto_{kind}"),
                     labels=(bi_names[study.mo_objectives[0]], bi_names[study.mo_objectives[1]]),
                     points=so_pts, knee=kn, all_F=shown)
            Xall = np.vstack([d["X"][d["front"].astype(bool)] for runs in algs.values() for d in runs])
            Fall = np.vstack([d["F"][d["front"].astype(bool)] for runs in algs.values() for d in runs])
            j = int(np.argmin(np.linalg.norm(Fall - kn, axis=1)))
            with open(os.path.join(TAB, f"knee_{kind}.json"), "w") as f:
                json.dump({"F": kn.tolist(), "theta": Xall[j].tolist()}, f, indent=2)

    section("T9", sec_T9)

    # ---------------------------------------------- T6/T6b/F7 ablation (2^3 factorial)
    def sec_T6():
        data = {}
        for a in dict.fromkeys((REF, "Proposed", "L-SHADE", "L-SHADE+PS")):
            if "PID" in nominal and a in nominal["PID"]:
                data[a] = np.array([float(d["f_best"]) for d in nominal["PID"][a]])
        for a, runs in ablation.get("PID", {}).items():
            data[a] = np.array([float(d["f_best"]) for d in runs])
        order = [a for a in cfg["ablation"] if a in data] + [a for a in data if a not in cfg["ablation"]]
        data = {a: data[a] for a in order}
        if len(data) > 1 and REF in data:
            cmp = {c["algorithm"]: c for c in compare_to_reference(data, REF)}
            rows = []
            for a, v in data.items():
                code = FACTORIAL.get(a)
                rows.append({"Variant": a, "OBL/Levy/PS": "".join("+" if c else "-" for c in code) if code else "",
                             **{k.capitalize(): x for k, x in describe(v).items()},
                             "p (Holm)": cmp.get(a, {}).get("p_holm", "--"), "A12": cmp.get(a, {}).get("A12", "--"),
                             "+/=/-": cmp.get(a, {}).get("sign", "ref")})
            write_table(rows, ["Variant", "OBL/Levy/PS", "Mean", "Std", "Best", "Median", "Worst", "p (Holm)", "A12",
                               "+/=/-"],
                        os.path.join(TAB, "T6_ablation"),
                        caption=f"{study.title}: ablation of the proposed optimiser (PID). 'L-SHADE+PS' is the "
                                "critical control (L-SHADE with the same final pattern search).",
                        label=f"tab:{study.key}_abl", bold_min_cols=("Mean", "Median"))
            P.boxplot(data, os.path.join(FIG, "F7_ablation"), ylabel="Best cost")
            eff = factorial_effects(data)
            if eff:
                write_table(eff, ["Term", "Effect on log10 cost", "95% CI low", "95% CI high", "Significant"],
                            os.path.join(TAB, "T6b_factorial_effects"),
                            caption=f"{study.title}: 2$^3$ factorial analysis of the three components (PID). "
                                    "Effect = mean log10 cost at '+' minus at '-' of the contrast; negative = lowers "
                                    "the cost; percentile bootstrap 95\\% CI.",
                            label=f"tab:{study.key}_fact")

    section("T6", sec_T6)

    # ------------------------------------------ F8 parameter sensitivity (one at a time,
    # identical disturbance realisation at every sweep point)
    def sec_F8():
        """One-at-a-time sweeps: ``sens_seeds`` UNSEEN disturbance realisations per
        sweep point (the same seed set at every point, so only the parameter
        changes), plant-infeasible points excluded (not charged), median + IQR."""
        nseed = int(cfg.get("sens_seeds", 10))
        rows = []
        for pname in study.sensitivity:
            lo, hi = pl.uncertain[pname]
            vals = np.linspace(lo, hi, cfg["sens_points"])
            med, q1, q3 = ({l: [] for l in sub} for _ in range(3))
            for v in vals:
                sc = make_scenarios(pl, study.train_scenario, K=nseed, seed=cfg["train_seed"] + 4242, uncertain=False,
                                    fixed={pname: float(v)}, ctrl_init=study.ctrl_init, check_traj=True)
                ok = sc.valid
                if not ok.any():
                    for l in sub:
                        med[l].append(np.nan); q1[l].append(np.nan); q3[l].append(np.nan)
                    rows.append({"Parameter": pname, "Value": float(v), "Feasible seeds": 0})
                    continue
                rr = ev_par(sub, sc.subset(np.where(ok)[0]), f"F8_{pname}_{v:.6g}", lqi)
                row = {"Parameter": pname, "Value": float(v), "Feasible seeds": int(ok.sum())}
                for l in sub:
                    J = _J(study, rr[l], norm) if l in rr else np.array([np.nan])
                    med[l].append(float(np.nanmedian(J))); q1[l].append(float(np.nanpercentile(J, 25)))
                    q3[l].append(float(np.nanpercentile(J, 75)))
                    row[l] = float(np.nanmedian(J))
                rows.append(row)
            P.sweep_band(vals, med, q1, q3, os.path.join(FIG, f"F8_sensitivity_{pname}"), pname, "Cost J",
                         nominal=pl.params[pname])
        if rows:
            write_table(rows, ["Parameter", "Value", "Feasible seeds"] + list(sub),
                        os.path.join(TAB, "T21_oat_sensitivity"),
                        caption=f"{study.title}: one-at-a-time parameter sweeps, median cost J over {nseed} "
                                "unseen disturbance realisations (same realisations at every sweep point); "
                                "plant-infeasible points excluded. Bands in F8 are inter-quartile ranges.",
                        label=f"tab:{study.key}_oat")

    section("F8", sec_F8)

    # ---------------------------------------------- F9 noise sensitivity
    def sec_F9():
        if len(study.noise_levels) <= 1:
            return
        nseed = int(cfg.get("sens_seeds", 10))   # noise realisations per level (median + IQR)
        stat = {m: {q: {l: [] for l in sub} for q in ("med", "q1", "q3")} for m in ("trk", "tv")}
        rows = []
        for s in study.noise_levels:
            sc = make_scenarios(pl, study.train_scenario, K=nseed, seed=cfg["train_seed"] + 99, uncertain=False,
                                noise_std=s)
            rr = ev_par(sub, sc, f"F9_{s:.6g}", lqi)
            row = {"Noise std": float(s)}
            for l in sub:
                m = rr.get(l)
                trk = np.asarray(m[study.track], float) / norm[study.track] if m else np.array([np.nan])
                tv = np.asarray(m["tv"], float) / norm["tv"] if m else np.array([np.nan])
                for key, x in (("trk", trk), ("tv", tv)):
                    stat[key]["med"][l].append(float(np.nanmedian(x)))
                    stat[key]["q1"][l].append(float(np.nanpercentile(x, 25)))
                    stat[key]["q3"][l].append(float(np.nanpercentile(x, 75)))
                row[f"{l} {study.track.upper()}"] = float(np.nanmedian(trk))
                row[f"{l} TV"] = float(np.nanmedian(tv))
            rows.append(row)
        P.sweep_band(study.noise_levels, stat["trk"]["med"], stat["trk"]["q1"], stat["trk"]["q3"],
                     os.path.join(FIG, "F9_noise_tracking"), f"Noise std ({pl.y_label})", f"{study.track.upper()} (norm.)")
        P.sweep_band(study.noise_levels, stat["tv"]["med"], stat["tv"]["q1"], stat["tv"]["q3"],
                     os.path.join(FIG, "F9_noise_tv"), f"Noise std ({pl.y_label})", "TV(u) (norm.)")
        cols = ["Noise std"] + [c for l in sub for c in (f"{l} {study.track.upper()}", f"{l} TV")]
        write_table(rows, cols, os.path.join(TAB, "T22_noise_sensitivity"),
                    caption=f"{study.title}: measurement-noise sensitivity, median over {nseed} noise realisations "
                            "per level (normalised tracking cost and control effort); bands in F9 are IQR.",
                    label=f"tab:{study.key}_noise")

    section("F9", sec_F9)

    # ------------------ T20/F12 Morris elementary effects (global sensitivity)
    def sec_T20():
        """Morris screening over ALL uncertain parameters (not only ``study.sensitivity``):
        r trajectories x (d+1) plants, identical disturbance realisation, controller
        trim from the nominal model, plant-infeasible points excluded. mu* = mean |EE|
        (importance incl. interactions), sigma = std EE (non-linearity/interaction)."""
        names = list(pl.uncertain)
        d = len(names)
        if d == 0:
            return
        r, levels = int(cfg.get("morris_r", 12)), int(cfg.get("morris_levels", 6))
        rng = np.random.default_rng(cfg["train_seed"] + 77)
        X, traj, pidx, sgn, delta = morris_design(d, r, levels, rng)
        K = len(X)
        prm = {k: np.full(K, float(v)) for k, v in pl.params.items()}
        for i, nm in enumerate(names):
            lo, hi = pl.uncertain[nm]
            prm[nm] = lo + X[:, i] * (hi - lo)
        sc = make_scenarios(pl, study.train_scenario, K=K, seed=cfg["train_seed"] + 4343, params=prm,
                            ctrl_init=study.ctrl_init, check_traj=True)
        sc = _same_disturbance(sc)
        valid = sc.valid
        rr = ev_par(sub, sc.subset(np.where(valid)[0]), "T20_morris", lqi)
        rows, mu_star = [], {}
        for l in sub:
            if l not in rr:
                continue
            J = np.full(K, np.nan)
            J[valid] = _J(study, rr[l], norm)
            logJ = np.log10(np.maximum(J, 1e-12))     # EE on log10 J: relative sensitivity
            EE = {nm: [] for nm in names}
            for k in range(1, K):
                if pidx[k] < 0 or traj[k] != traj[k - 1]:
                    continue
                if np.isfinite(logJ[k]) and np.isfinite(logJ[k - 1]):
                    EE[names[pidx[k]]].append((logJ[k] - logJ[k - 1]) / (sgn[k] * delta))
            mu_star[l] = {}
            for nm in names:
                e = np.asarray(EE[nm], float)
                mu_star[l][nm] = float(np.mean(np.abs(e))) if len(e) else np.nan
                rows.append({"Controller": l, "Parameter": nm, "n EE": int(len(e)),
                             "mu": float(np.mean(e)) if len(e) else np.nan, "mu*": mu_star[l][nm],
                             "sigma": float(np.std(e, ddof=1)) if len(e) > 1 else np.nan})
        if rows:
            write_table(rows, ["Controller", "Parameter", "n EE", "mu", "mu*", "sigma"],
                        os.path.join(TAB, "T20_morris"),
                        caption=f"{study.title}: Morris elementary effects of log10 J over all {d} uncertain "
                                f"parameters ({r} trajectories, {levels} levels, unit-hypercube step "
                                f"{delta:.3g}); {int((~valid).sum())} plant-infeasible points excluded. "
                                "mu* = mean |EE| (overall importance), sigma = std EE (non-linearity / interactions).",
                        label=f"tab:{study.key}_morris", bold_min_cols=())
            by_param = {nm: {l: mu_star[l][nm] for l in mu_star} for nm in names}
            P.grouped_bars(by_param, names, list(mu_star), os.path.join(FIG, "F12_morris_mustar"),
                           "Morris $\\mu^*$ (log$_{10}$ J)")
            summary["morris"] = {l: mu_star[l] for l in mu_star}

    section("T20", sec_T20)

    # ------------------- T15b TRUE FE-budget sensitivity (separate runs)
    def sec_T15b():
        groups = sorted(g for g in os.listdir(os.path.join(root, "results")) if g.startswith("budget_x"))
        if not groups:
            return
        rows = []
        data_by_budget = {}
        for g in groups:
            frac = float(g[len("budget_x"):])
            grp = load_group(root, g)
            for kind, algs in grp.items():
                data_by_budget.setdefault((frac, kind), {}).update(
                    {a: np.array([float(d["f_best"]) for d in runs]) for a, runs in algs.items()})
        for kind in sorted({k for _, k in data_by_budget}):
            full = {a: np.array([float(d["f_best"]) for d in runs]) for a, runs in nominal.get(kind, {}).items()}
            budgets = sorted({f for f, k in data_by_budget if k == kind}) + [1.0]
            for frac in budgets:
                data = full if frac == 1.0 else data_by_budget[(frac, kind)]
                data = {a: v for a, v in data.items() if a in (REF, "Proposed", "L-SHADE+PS", "L-SHADE")}
                if not data:
                    continue
                cmp = ({c["algorithm"]: c for c in compare_to_reference(data, REF)}
                       if REF in data and len(data) > 1 else {})
                for a, v in data.items():
                    rows.append({"Type": kind, "Budget": f"{int(frac * 100)}%", "Algorithm": a, "Runs": len(v),
                                 "Median": float(np.median(v)), "Mean": float(v.mean()), "Std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                                 "p (Holm)": cmp.get(a, {}).get("p_holm", "--"), "A12": cmp.get(a, {}).get("A12", "--"),
                                 "+/=/-": cmp.get(a, {}).get("sign", "ref")})
        if rows:
            write_table(rows, ["Type", "Budget", "Algorithm", "Runs", "Median", "Mean", "Std", "p (Holm)", "A12", "+/=/-"],
                        os.path.join(TAB, "T15b_budget_true"),
                        caption=f"{study.title}: TRUE FE-budget sensitivity - separate optimisation runs with "
                                "25%/50% of the budget (the population-size schedule and the final pattern search "
                                "scale with the budget, so truncated curves in T15 are not equivalent); 100% = the "
                                f"nominal runs. Mann-Whitney U vs {REF} within each budget, Holm.",
                        label=f"tab:{study.key}_budget_true", bold_min_cols=("Median", "Mean"))

    section("T15b", sec_T15b)

    # ---------------- T23 robust-aggregation (risk measure) sensitivity
    def sec_T23():
        """Proposed-PID re-tuned on the SAME 32 training scenarios with different
        risk measures (mean+std = default robust group, CVaR, worst-case) and the
        nominal tuning; all runs of every group evaluated on the same out-of-sample
        plants (first 200 of the train Monte Carlo set)."""
        mc = S.get("mc_train")
        if mc is None:
            return
        groups = {"mean+std (robust)": robust.get("PID", {}).get(REF, []),
                  "nominal (mean, K=1)": nominal.get("PID", {}).get(REF, [])}
        for g in sorted(x for x in os.listdir(os.path.join(root, "results")) if x.startswith("risk_")):
            groups[g[len("risk_"):]] = load_group(root, g).get("PID", {}).get(REF, [])
        groups = {k: v for k, v in groups.items() if v}
        if len(groups) < 2:
            return
        n_sub = min(200, cfg["n_mc"])
        mc_s = mc.subset(np.where(mc.valid)[0][:n_sub])
        per = {}
        for g, runs in groups.items():
            cc = {f"r{i}": ("PID", d["x_best"].tolist()) for i, d in enumerate(runs)}
            rr = ev_par(cc, mc_s, f"T23_{g.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'p').replace(',', '')}")
            J = np.array([_J(study, rr[k], norm) for k in cc])          # (runs, plants)
            per[g] = {"mean": J.mean(1), "p95": np.percentile(J, 95, axis=1),
                      "cvar": np.array([np.mean(np.sort(j)[int(0.8 * len(j)):]) for j in J]), "worst": J.max(1)}
        ref_g = "mean+std (robust)" if "mean+std (robust)" in per else list(per)[0]
        rows = []
        for stat in ("mean", "p95", "cvar", "worst"):
            cmp = {c["algorithm"]: c for c in compare_to_reference({g: per[g][stat] for g in per}, ref_g)}
            for g in per:
                rows.append({"Statistic over plants": stat, "Risk measure": g, "Runs": len(per[g][stat]),
                             "Median over runs": float(np.median(per[g][stat])),
                             "Mean over runs": float(np.mean(per[g][stat])),
                             "p vs mean+std (Holm)": cmp.get(g, {}).get("p_holm", "--"),
                             "A12": cmp.get(g, {}).get("A12", "--"), "+/=/-": cmp.get(g, {}).get("sign", "ref")})
        write_table(rows, ["Statistic over plants", "Risk measure", "Runs", "Median over runs", "Mean over runs",
                           "p vs mean+std (Holm)", "A12", "+/=/-"], os.path.join(TAB, "T23_risk_measure"),
                    caption=f"{study.title}: sensitivity of scenario-robust tuning to the risk measure "
                            f"({REF}-PID; same {cfg['n_train_scen']} training scenarios; CVaR at alpha=0.8). "
                            f"Each run's solution evaluated on {len(mc_s.u_eq)} unseen plants; per-run mean, P95, "
                            "CVaR0.8 and worst cost compared across groups (Mann-Whitney U vs mean+std, Holm; "
                            "+ = mean+std better).", label=f"tab:{study.key}_risk",
                    bold_min_cols=("Median over runs", "Mean over runs"))

    section("T23", sec_T23)

    # ---------------- T24 controller-structure variants (e.g. gain schedule off)
    def sec_T24():
        if not study.variants:
            return
        base_runs = nominal.get("PID", {}).get(REF, [])
        if not base_runs or not S.get("mc"):
            return
        n_sub = min(200, cfg["n_mc"])
        rows = []
        # every Monte Carlo scenario: a structural element (e.g. the lambda gain schedule)
        # may be irrelevant on the training profile and matter only on an unseen one
        for scn, mc in S["mc"].items():
            mc_s = mc.subset(np.where(mc.valid)[0][:n_sub])
            cc = {f"r{i}": ("PID", d["x_best"].tolist()) for i, d in enumerate(base_runs)}
            rr = ev_par(cc, mc_s, f"T24_base_{scn}")
            vals = {"standard": np.array([float(np.mean(_J(study, rr[k], norm))) for k in cc])}
            for vname, vset in study.variants.items():
                runs = load_group(root, f"variant_{vname}").get("PID", {}).get(REF, [])
                if not runs:
                    continue
                cv = {f"r{i}": ("PID", d["x_best"].tolist(), {"set": dict(vset)}) for i, d in enumerate(runs)}
                rv = ev_par(cv, mc_s, f"T24_{vname}_{scn}")
                vals[vname] = np.array([float(np.mean(_J(study, rv[k], norm))) for k in cv])
            if len(vals) < 2:
                continue
            cmp = {c["algorithm"]: c for c in compare_to_reference(vals, "standard")}
            rows += [{"Scenario": scn, "Variant": g, "Runs": len(v), "Plants": len(mc_s.u_eq), "Mean J": float(v.mean()),
                      "Median J": float(np.median(v)), "Worst J": float(v.max()),
                      "p vs standard (Holm)": cmp.get(g, {}).get("p_holm", "--"),
                      "A12": cmp.get(g, {}).get("A12", "--"), "+/=/-": cmp.get(g, {}).get("sign", "ref")}
                     for g, v in vals.items()]
        if rows:
            write_table(rows, ["Scenario", "Variant", "Runs", "Plants", "Mean J", "Median J", "Worst J",
                               "p vs standard (Holm)", "A12", "+/=/-"],
                        os.path.join(TAB, "T24_structure_variants"),
                        caption=f"{study.title}: controller-structure variants ({REF}-PID re-tuned from scratch with "
                                f"the variant setting: {study.variants}); out-of-sample mean cost of every run on unseen "
                                "plants of each Monte Carlo scenario, Mann-Whitney U vs the standard structure, Holm "
                                "(+ = standard better).", label=f"tab:{study.key}_variants",
                        bold_min_cols=("Mean J", "Median J", "Worst J"))

    section("T24", sec_T24)

    # ------------------------------------- T13 fixed parameter sets
    def sec_T13():
        if not study.param_sets:
            return
        rows = []
        for sname, fixed in study.param_sets.items():
            sc = make_scenarios(pl, study.train_scenario, K=1, seed=cfg["train_seed"], uncertain=False, fixed=fixed,
                                ctrl_init=study.ctrl_init, check_traj=True)
            if not sc.valid[0]:
                print(f"[warn] {study.key}: parameter set {sname} has no feasible trim/trajectory")
            rr = eval_controllers(study, sub, sc, be_np, lqi=lqi)
            for l, m in rr.items():
                rows.append({"Case": sname, "Controller": l, study.track.upper(): float(m[study.track][0]),
                             "TV(u)": float(m["tv"][0]), pl.extra_label: float(m["extra"][0]),
                             "Viol.": float(m["viol"][0]), "J": float(_J(study, m, norm)[0]),
                             "Failed": int(m["failed"][0]), "Plant feasible": "yes" if sc.valid[0] else "NO"})
        write_table(rows, ["Case", "Controller", study.track.upper(), "TV(u)", pl.extra_label, "Viol.", "J", "Failed",
                           "Plant feasible"],
                    os.path.join(TAB, "T13_parameter_sets"), caption=f"{study.title}: performance at fixed parameter sets.",
                    label=f"tab:{study.key}_psets")

    section("T13", sec_T13)

    # ------------------------------------- T14 implementability (slower ZOH controller)
    def sec_T14():
        if not study.controller_period:
            return
        lin_sub = {l: e for l, e in sub.items() if _split(e)[0] != "LQI" and not _split(e)[2]}
        cp = {f"{l} @ {study.controller_period * 1e3:.0f} ms": (_split(e)[0], _split(e)[1],
                                                                {"period": study.controller_period})
              for l, e in lin_sub.items()}
        cp.update(lin_sub)
        rows = []
        for scn in [study.train_scenario] + list(study.test_scenarios):
            sc = make_scenarios(pl, scn, K=1, seed=cfg["train_seed"] + 17, uncertain=False)
            for l, m in eval_controllers(study, cp, sc, be_np).items():
                rows.append({"Scenario": scn, "Controller": l, study.track.upper(): float(m[study.track][0]),
                             "TV(u)": float(m["tv"][0]), "J": float(_J(study, m, norm)[0]), "Failed": int(m["failed"][0])})
        base_p = study.ctrl_period or pl.dt
        write_table(rows, ["Scenario", "Controller", study.track.upper(), "TV(u)", "J", "Failed"],
                    os.path.join(TAB, "T14_implementability"),
                    caption=f"{study.title}: degradation when the controller runs at {study.controller_period} s (ZOH) "
                            f"instead of the tuning rate {base_p:g} s.",
                    label=f"tab:{study.key}_impl")

    section("T14", sec_T14)

    # ------------------------------------- T16 cost-weight / T18 search-box sensitivity
    def _sens_table(prefix, label_fn, tabname, caption):
        rows = []
        base = nominal.get("PID", {}).get(REF)
        cases = ([("x1 (paper)", base)] if base else [])
        for gdir in sorted(glob.glob(os.path.join(root, "results", prefix + "*"))):
            g = load_group(root, os.path.basename(gdir)).get("PID", {}).get(REF)
            if g:
                cases.append((label_fn(os.path.basename(gdir)), g))
        for name, runs in cases:
            rep = median_run(runs)
            th = rep["x_best"]
            m = simulate(pl, sc_nom, "PID", np.array([th]), be_np, oust=study.oust, ctrl_period=study.ctrl_period)
            fb = np.array([float(d["f_best"]) for d in runs])
            row = {"Case": name, "Runs": len(runs), "Kp": th[0], "Ki": th[1], "Kd": th[2],
                   study.track.upper() + " (norm.)": float(m[study.track][0, 0]) / norm[study.track],
                   "TV (norm.)": float(m["tv"][0, 0]) / norm["tv"], "Extra (norm.)": float(m["extra"][0, 0]) / norm["extra"],
                   "J median": float(np.median(fb))}
            if "ub" in rep:
                ub = np.asarray(rep["ub"])
                row["Active bounds"] = int(np.sum(np.asarray(th)[:3] >= 0.99 * ub[:3]))
            rows.append(row)
        if len(rows) > 1:
            write_table(rows, ["Case", "Runs", "Kp", "Ki", "Kd", study.track.upper() + " (norm.)", "TV (norm.)",
                               "Extra (norm.)", "J median", "Active bounds"],
                        os.path.join(TAB, tabname), caption=caption, label=f"tab:{study.key}_{tabname}")

    def _wlabel(g):
        a, b = g[len("weights_wu"):].split("_wx")
        return f"w_u x{a}, w_x x{b}"

    section("T16", lambda: _sens_table("weights_", _wlabel, "T16_weight_sensitivity",
                                       f"{study.title}: effect of the cost weights on the {REF}-PID solution "
                                       "(median run). Note: J medians of different weight settings are not comparable."))
    section("T18", lambda: _sens_table("box_", lambda g: f"gain box x{g[len('box_x'):]}", "T18_box_sensitivity",
                                       f"{study.title}: effect of the search box (gain upper bounds scaled) on the "
                                       f"{REF}-PID solution (median run); 'Active bounds' = gains at their upper bound."))

    # ------------------------------------- T17 integration-step (dt) convergence
    def sec_T17():
        rows = []
        cands = {l: e for l, e in sub.items() if _split(e)[0] != "LQI"}
        for scn in [study.train_scenario] + list(study.test_scenarios)[:1]:
            sc = make_scenarios(pl, scn, K=1, seed=_seed_of(cfg, scn, study.train_scenario), uncertain=False)
            res = {1: eval_controllers(study, cands, sc, be_np)}
            period = study.ctrl_period or pl.dt   # controller keeps its rate; only the plant step is refined
            for f in cfg.get("dt_factors", [2, 4]):
                scf, plf = refine_scenario(sc, pl, f)
                cc = {l: (_split(e)[0], _split(e)[1], {**_split(e)[2], "period": period}) for l, e in cands.items()}
                res[f] = eval_controllers(study, cc, scf, be_np, plant=plf)
            fmax = max(res)
            for l in cands:
                Jf = {f: float(_J(study, res[f][l], norm)[0]) for f in res}
                row = {"Scenario": scn, "Controller": l, "J (dt)": Jf[1]}
                for f in res:
                    if f > 1:
                        row[f"J (dt/{f})"] = Jf[f]
                row["rel. err. dt vs finest"] = abs(Jf[1] - Jf[fmax]) / max(abs(Jf[fmax]), 1e-12)
                rows.append(row)
        cols = ["Scenario", "Controller", "J (dt)"] + [f"J (dt/{f})" for f in cfg.get("dt_factors", [2, 4])] + \
               ["rel. err. dt vs finest"]
        write_table(rows, cols, os.path.join(TAB, "T17_dt_convergence"),
                    caption=f"{study.title}: integration-step convergence (plant RK4 step dt={pl.dt:g} s refined; "
                            "controller rate and disturbance realisation unchanged).",
                    label=f"tab:{study.key}_dt")
        summary["dt_max_rel_err"] = float(np.max([r["rel. err. dt vs finest"] for r in rows])) if rows else np.nan

    section("T17", sec_T17)

    # --------------------------------------------- T10-T12 setup tables
    def sec_T10():
        rows = [{"Parameter": k, "Nominal": v, "Range": (f"[{pl.uncertain[k][0]:.4g}, {pl.uncertain[k][1]:.4g}]"
                 if k in pl.uncertain else "fixed"), "Description": getattr(pl, "param_desc", {}).get(k, "")}
                for k, v in pl.params.items()]
        write_table(rows, ["Parameter", "Nominal", "Range", "Description"], os.path.join(TAB, "T10_plant_parameters"),
                    caption=f"{study.title}: model parameters and uncertainty ranges.", label=f"tab:{study.key}_params")
        rows = [{"Algorithm": a, "Settings": s} for a, s in ALGO_SETTINGS.items()]
        rows.append({"Algorithm": "Protocol", "Settings": f"{cfg['n_runs']} runs, FE budget {cfg['fes_per_dim']}*d, "
                                                         f"pop {cfg['pop']}, robust K={cfg['n_train_scen']}, "
                                                         f"MC N={cfg['n_mc']}, MO runs {cfg['mo_runs']}"})
        write_table(rows, ["Algorithm", "Settings"], os.path.join(TAB, "T11_algorithm_settings"),
                    caption="Algorithm settings (common to all studies).", label=f"tab:{study.key}_alg")
        rows = []
        for kind, b in setup["bounds"].items():
            rows.append({"Type": kind, "Lower": str(np.round(b["lb"], 5).tolist()), "Upper": str(np.round(b["ub"], 5).tolist())})
        rel = setup.get("relay")
        rows.append({"Type": "relay", "Lower": f"Ku={rel['Ku']:.4g}, a={rel['a']:.3g}" if rel else "failed",
                     "Upper": f"Pu={rel['Pu']:.4g} s, d={rel['d']:.3g}" if rel else ""})
        write_table(rows, ["Type", "Lower", "Upper"], os.path.join(TAB, "T12_bounds"),
                    caption=f"{study.title}: search space (upper gain bounds = multiples of Tyreus-Luyben gains, capped; "
                            "FOPID Ki/Kd bounds normalised at the relay ultimate frequency).",
                    label=f"tab:{study.key}_bounds")
        if getattr(pl, "scenario_desc", None):
            names = [study.train_scenario] + [s for s in study.test_scenarios if s != study.train_scenario]
            names += [s for s in pl.scenario_desc if s not in names]
            mc_scen = study.mc_scenarios or ([study.train_scenario] + list(study.test_scenarios))
            rows = [{"Scenario": s, "Role": ("training" if s == study.train_scenario else "unseen test")
                     + (", Monte Carlo" if s in mc_scen else ""),
                     "Horizon (s)": float(pl.scenario_T.get(s, pl.T_final)),
                     "Description": pl.scenario_desc.get(s, "")} for s in names]
            write_table(rows, ["Scenario", "Role", "Horizon (s)", "Description"], os.path.join(TAB, "T25_scenarios"),
                        caption=f"{study.title}: operating scenarios (profiles of the reference and exogenous inputs).",
                        label=f"tab:{study.key}_scen")

    section("T10", sec_T10)
    write_summary()
    if summary["errors"]:
        print(f"[warn] {study.key}: analysis finished with failed sections: {list(summary['errors'])}", flush=True)
