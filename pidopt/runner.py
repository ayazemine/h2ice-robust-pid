"""Parallel experiment runner with work stealing across CPU and GPU workers.

* Every (study, group, algorithm, controller, seed) run is an independent job
  whose result is written to <out>/results/<group>/...npz (resumable: an
  existing file is skipped). <out> is the study folder for the paper protocol
  and <study>/_quick for ``--quick`` so smoke-test results can never be mixed
  into the paper results; ``results/protocol.json`` stores the protocol
  fingerprint and a run with a different protocol is refused.
* Worker processes: ``cpu_workers`` NumPy workers + ``procs_per_gpu`` torch
  workers per GPU. CPU-preferred jobs may be stolen by GPU workers (they then
  run on NumPy, so results/timings never depend on the worker). Scenario-robust
  tuning and the analysis stage are PINNED to the GPU workers when GPUs exist
  (never stolen), so every run of a group uses one backend (bit-level
  reproducibility within a group).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import traceback

import numpy as np

_DEVICE = "numpy"


# ------------------------------------------------------------- study loading
def load_study(folder):
    folder = os.path.abspath(folder)
    name = "study_" + os.path.basename(folder).replace("-", "_")
    if name in sys.modules:
        mod = sys.modules[name]
    else:
        spec = importlib.util.spec_from_file_location(name, os.path.join(folder, "study.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    st = mod.build()
    st.folder = folder
    return st


PROTOCOL_KEYS = ("fes_per_dim", "pop", "n_train_scen", "train_seed", "mc_seed", "mo_pop", "mo_fes",
                 "n_runs", "algorithms", "robust_algorithms", "kinds", "n_mc", "n_mc_allruns", "mo_runs",
                 "mo_algorithms", "mc_spread_ext")


def out_dir(folder, cfg):
    """Root of all outputs of one study under one protocol (paper vs quick)."""
    tag = cfg.get("tag", "full")
    return os.path.abspath(folder) if tag == "full" else os.path.join(os.path.abspath(folder), "_" + tag)


def result_path(root, group, alg, kind, seed):
    return os.path.join(root, "results", group, f"{alg}__{kind}__s{seed:03d}.npz")


def setup_path(root):
    return os.path.join(root, "results", "setup.json")


def load_setup(root):
    with open(setup_path(root)) as f:
        return json.load(f)


def check_protocol(root, cfg):
    """Refuse to add runs made under a different protocol to existing results."""
    p = os.path.join(root, "results", "protocol.json")
    cur = {k: cfg[k] for k in PROTOCOL_KEYS}
    if os.path.exists(p):
        with open(p) as f:
            old = json.load(f)
        # keys absent from an older fingerprint are taken as unchanged (backward compatible)
        diff = {k: (old.get(k, cur[k]), cur[k]) for k in cur if old.get(k, cur[k]) != cur[k]}
        if diff and not cfg.get("force_protocol"):
            raise SystemExit(f"[runner] {root}: existing results were produced with protocol {old}, "
                             f"current protocol is {cur}. Use another folder or --force-protocol.")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(cur, f, indent=2)


def weight_group(fac):
    return f"weights_wu{fac[0]:g}_wx{fac[1]:g}"


def box_group(f):
    return f"box_x{f:g}"


def budget_group(f):
    return f"budget_x{f:g}"


def job_seed(alg, kind, run):
    return run + 1  # common random numbers: run i of every algorithm uses the same seed


# ----------------------------------------------------------------- caches
_SCEN_CACHE = {}


def get_scenarios(study, kind_of_set, cfg):
    from .simulate import make_scenarios
    key = (study.folder, kind_of_set, cfg["n_train_scen"], cfg["train_seed"])
    if key not in _SCEN_CACHE:
        pl = study.plant
        if kind_of_set == "nominal":
            # nominal plant; nominal_K disturbance realisations (seeds) to avoid single-seed tuning
            sc = make_scenarios(pl, study.train_scenario, K=study.nominal_K, seed=cfg["train_seed"],
                                uncertain=False, noise_std=study.train_noise, check_traj=True)
        elif kind_of_set == "robust":
            sc = make_scenarios(pl, study.train_scenario, K=cfg["n_train_scen"], seed=cfg["train_seed"],
                                uncertain=True, include_nominal=True, noise_std=study.train_noise,
                                ctrl_init=study.ctrl_init, check_traj=True)
        else:
            raise ValueError(kind_of_set)
        bad = ~sc.valid
        if bad.any():
            print(f"[warn] {study.key}: {(~sc.eq_ok).sum()} training scenarios without feasible trim and "
                  f"{(sc.eq_ok & ~sc.traj_ok).sum()} with an actuator-infeasible trajectory -> excluded", flush=True)
            if not sc.valid.any():
                raise RuntimeError(f"{study.key}: no feasible {kind_of_set} training scenario")
            sc = sc.subset(np.where(sc.valid)[0])
        _SCEN_CACHE[key] = sc
    return _SCEN_CACHE[key]


def backend_for_job():
    from .backend import make_backend
    return make_backend(_DEVICE)


def max_batch(cfg):
    return cfg["max_batch_gpu"] if _DEVICE.startswith("torch:cuda") else cfg["max_batch_cpu"]


# ----------------------------------------------------------------- jobs
def _save_npz(out, **arrays):
    """Atomic write (a killed job never leaves a truncated result behind)."""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".part"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, out)


def study_with_weights(study, factors):
    import copy
    st = copy.copy(study)
    st.w_u = study.w_u * factors[0]
    st.w_x = study.w_x * factors[1]
    return st


def run_setup(job, cfg):
    from .simulate import make_scenarios
    from .tuning_rules import make_bounds, normalisation, relay_test, zn_tl

    study = load_study(job["folder"])
    pl = study.plant
    root = out_dir(study.folder, cfg)
    os.makedirs(os.path.join(root, "results"), exist_ok=True)
    if os.path.exists(setup_path(root)) and not cfg.get("force_setup", False):
        return f"setup {study.key}: kept existing setup.json (use --force-setup to redo)"
    sc = make_scenarios(pl, study.train_scenario, K=1, seed=cfg["train_seed"], uncertain=False, check_traj=True)
    info = {"study": study.key, "title": study.title, "x_eq": sc.x_eq[0].tolist(), "u_eq": float(sc.u_eq[0]),
            "y_eq": float(sc.y_eq[0]), "trim_ok": bool(sc.eq_ok[0]), "traj_ok": bool(sc.traj_ok[0]),
            "state_names": pl.state_names}
    if not sc.valid[0]:
        print(f"[warn] {study.key}: NOMINAL plant cannot follow the training scenario within the actuator range",
              flush=True)
    relay = relay_test(study, sc)
    info["relay"] = relay
    base = None
    if relay is not None:
        rules = zn_tl(relay)
        info["ZN"], info["TL"] = rules["ZN"], rules["TL"]
        base = rules["TL"]
    else:
        info["ZN"] = info["TL"] = None
    info["industry"] = {k: list(map(float, v)) for k, v in study.industry.items()}
    norm, ok = normalisation(study, sc, base) if base is not None else ({}, False)
    info["norm_source"] = "TL"
    if not ok:
        cands = list(study.industry.items()) + [("fallback", study.fallback_gains)]
        for name, th in cands:
            if th:
                norm, ok = normalisation(study, sc, th)
                if ok:
                    info["norm_source"] = name
                    if base is None:
                        base = list(th)
                    break
    if not ok:
        norm = {"itae": 1.0, "tv": 1.0, "extra": 1.0, "iae": 1.0, "ise": 1.0}
        info["norm_source"] = "none"
    info["norm"] = norm
    info["bound_base"] = base
    info["wc_proxy"] = (2 * np.pi / relay["Pu"]) if relay else None
    info["bounds"] = {}
    for kind in list(cfg["kinds"]) + list(study.extra_kinds):
        lb, ub = make_bounds(study, kind, base if base is not None else None, wc=info["wc_proxy"])
        info["bounds"][kind] = {"lb": lb.tolist(), "ub": ub.tolist()}
    with open(setup_path(root), "w") as f:
        json.dump(info, f, indent=2)
    return f"setup {study.key}: relay={'ok' if relay else 'FAILED'} norm={info['norm_source']}"


def run_tune(job, cfg):
    from .objective import Objective
    from .optimizers import run_algorithm

    study = load_study(job["folder"])
    root = out_dir(study.folder, cfg)
    setup = load_setup(root)
    out = result_path(root, job["group"], job["alg"], job["kind"], job["seed"])
    if os.path.exists(out):
        return "skip"
    be = backend_for_job()
    robust = job["group"] == "robust" or bool(job.get("risk"))
    sc = get_scenarios(study, "robust" if robust else "nominal", cfg)
    if job.get("set"):   # controller-structure variant: fixed plant/controller parameters
        sc = sc.with_params(**job["set"])
    if job["group"].startswith("weights"):
        study = study_with_weights(study, job["factors"])
    # nominal tuning = plain mean over the nominal_K disturbance seeds (no variance term);
    # the risk measure (study.risk, e.g. mean+std, or job['risk'] for T23) is used only
    # for scenario-robust tuning
    obj = Objective(study, job["kind"], sc, be, setup["norm"], max_batch=max_batch(cfg),
                    risk=(job.get("risk") or None) if robust else "mean")
    lb = np.array(setup["bounds"][job["kind"]]["lb"])
    ub = np.array(setup["bounds"][job["kind"]]["ub"])
    if job.get("box"):   # search-box sensitivity: scale the gain upper bounds
        ub = ub.copy()
        ub[:3] = ub[:3] * job["box"]
    t0 = time.perf_counter()
    max_fes = int(round(cfg["fes_per_dim"] * len(lb) * job.get("budget", 1.0)))
    res = run_algorithm(job["alg"], obj, lb, ub, max_fes, cfg["pop"], job["seed"])
    dt = time.perf_counter() - t0
    _save_npz(out, x_best=res["x_best"], f_best=res["f_best"], curve_fes=res["curve_fes"],
              curve_f=res["curve_f"], fes=res["fes"], runtime=dt, n_sims=obj.n_sims, device=_DEVICE,
              lb=lb, ub=ub)
    return f"{study.key} {job['group']} {job['alg']} {job['kind']} s{job['seed']} f={res['f_best']:.4g} ({dt:.0f}s)"


def run_mo(job, cfg):
    from .moo import nsga2
    from .objective import BiObjective

    study = load_study(job["folder"])
    root = out_dir(study.folder, cfg)
    setup = load_setup(root)
    out = result_path(root, "mo", job["alg"], job["kind"], job["seed"])
    if os.path.exists(out):
        return "skip"
    be = backend_for_job()
    sc = get_scenarios(study, "nominal", cfg)
    obj = BiObjective(study, job["kind"], sc, be, setup["norm"], max_batch=max_batch(cfg), risk="mean")
    lb = np.array(setup["bounds"][job["kind"]]["lb"])
    ub = np.array(setup["bounds"][job["kind"]]["ub"])
    t0 = time.perf_counter()
    if job["alg"] == "NSGA-II":
        res = nsga2(obj, lb, ub, cfg["mo_pop"], cfg["mo_fes"], job["seed"])
    else:
        from .moo import moead
        res = moead(obj, lb, ub, cfg["mo_pop"], cfg["mo_fes"], job["seed"])
    dt = time.perf_counter() - t0
    _save_npz(out, X=res["X"], F=res["F"], front=res["front"], runtime=dt)
    return f"{study.key} MO {job['alg']} {job['kind']} s{job['seed']} ({dt:.0f}s)"


def run_analyze(job, cfg):
    from .analysis import analyze_study
    analyze_study(job["folder"], _DEVICE, cfg)
    return f"analysis {os.path.basename(job['folder'])} done"


def run_bench(job, cfg):
    from .bench import device_benchmark
    return device_benchmark(job["folder"], cfg, _DEVICE)


DISPATCH = {"setup": run_setup, "tune": run_tune, "mo": run_mo, "analyze": run_analyze, "bench": run_bench}


def job_out(job, cfg):
    root = out_dir(job["folder"], cfg)
    return result_path(root, "mo" if job["type"] == "mo" else job["group"], job["alg"], job["kind"], job["seed"])


def build_jobs(folders, stage, cfg):
    jobs = []
    ref = cfg.get("ref_algorithm", "Proposed")   # reference optimiser for the derived groups
    for folder in folders:
        folder = os.path.abspath(folder)
        if stage == "setup":
            jobs.append({"type": "setup", "folder": folder, "prefer": "cpu"})
        elif stage == "tune":
            study = load_study(folder)
            for kind in cfg["kinds"]:
                for run in range(cfg["n_runs"]):
                    for alg in cfg["algorithms"]:
                        jobs.append({"type": "tune", "folder": folder, "group": "nominal", "alg": alg,
                                     "kind": kind, "seed": job_seed(alg, kind, run), "prefer": "cpu"})
                    for alg in cfg["robust_algorithms"]:
                        jobs.append({"type": "tune", "folder": folder, "group": "robust", "alg": alg,
                                     "kind": kind, "seed": job_seed(alg, kind, run), "prefer": "gpu", "pin": True})
            for kind in study.extra_kinds:   # plant-specific structures (e.g. cascade), tuned like the PID
                for run in range(cfg["n_runs"]):
                    for alg in cfg.get("extra_kind_algorithms", [ref, "L-SHADE"]):
                        jobs.append({"type": "tune", "folder": folder, "group": "nominal", "alg": alg,
                                     "kind": kind, "seed": job_seed(alg, kind, run), "prefer": "cpu"})
            for run in range(cfg["n_runs"]):
                for alg in cfg["ablation"]:
                    if alg in ("Proposed", "L-SHADE", "L-SHADE+PS"):
                        continue  # reuse the nominal runs of these algorithms
                    jobs.append({"type": "tune", "folder": folder, "group": "ablation", "alg": alg,
                                 "kind": "PID", "seed": job_seed(alg, "PID", run), "prefer": "cpu"})
            for fac in cfg.get("weight_factors", []):
                for run in range(cfg["n_weight_runs"]):
                    jobs.append({"type": "tune", "folder": folder, "group": weight_group(fac), "alg": ref,
                                 "kind": "PID", "seed": job_seed(ref, "PID", run), "factors": list(fac),
                                 "prefer": "cpu"})
            for f in cfg.get("box_factors", []):
                for run in range(cfg["n_weight_runs"]):
                    jobs.append({"type": "tune", "folder": folder, "group": box_group(f), "alg": ref,
                                 "kind": "PID", "seed": job_seed(ref, "PID", run), "box": float(f),
                                 "prefer": "cpu"})
            # TRUE budget sensitivity (T15b): the budget-dependent components (LPSR schedule,
            # final pattern search) are re-run with a smaller FE budget, not read off truncated curves
            for f in cfg.get("budget_factors", []):
                for run in range(cfg.get("n_budget_runs", 10)):
                    for alg in dict.fromkeys((ref, "Proposed", "L-SHADE+PS", "L-SHADE")):
                        jobs.append({"type": "tune", "folder": folder, "group": budget_group(f), "alg": alg,
                                     "kind": "PID", "seed": job_seed(alg, "PID", run), "budget": float(f),
                                     "prefer": "cpu"})
            # robust-aggregation sensitivity (T23): scenario-robust Proposed-PID with CVaR / worst-case
            for rk in cfg.get("risk_measures", []):
                for run in range(cfg.get("n_risk_runs", 10)):
                    jobs.append({"type": "tune", "folder": folder, "group": f"risk_{rk}", "alg": ref,
                                 "kind": "PID", "seed": job_seed(ref, "PID", run), "risk": rk,
                                 "prefer": "gpu", "pin": True})
            # controller-structure variants declared by the study (T24), e.g. gain schedule off:
            # re-tuned from scratch with the variant parameters (fair comparison)
            for vname, vset in study.variants.items():
                for run in range(cfg.get("n_variant_runs", 10)):
                    jobs.append({"type": "tune", "folder": folder, "group": f"variant_{vname}", "alg": ref,
                                 "kind": "PID", "seed": job_seed(ref, "PID", run), "set": dict(vset),
                                 "prefer": "cpu"})
            for kind in cfg["kinds"]:
                for run in range(cfg["mo_runs"]):
                    for alg in cfg.get("mo_algorithms", ["NSGA-II"]):
                        jobs.append({"type": "mo", "folder": folder, "alg": alg, "kind": kind,
                                     "seed": run + 1, "prefer": "cpu"})
        elif stage == "analyze":
            jobs.append({"type": "analyze", "folder": folder, "prefer": "gpu", "pin": True})
        elif stage == "bench":
            jobs.append({"type": "bench", "folder": folder, "prefer": "gpu", "pin": True})
    # heaviest first (robust jobs) for better load balance
    jobs.sort(key=lambda j: 0 if j.get("group") == "robust" else 1)
    return jobs


# ------------------------------------------------------------- workers
def _worker(kind, gpu_id, queues, q_res, cfg):
    global _DEVICE
    import queue as _q
    if kind == "gpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        _DEVICE = "torch:cuda:0"
        try:
            import torch
            torch.set_num_threads(1)
        except Exception:
            _DEVICE = "numpy"
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        _DEVICE = "numpy"
    home = _DEVICE
    # queues: [(queue, is_own)] in priority order; pinned GPU jobs are only in the GPU workers' list
    while True:
        job, stolen = None, False
        for q, own in queues:
            try:
                # pipe-based queues are filled by a feeder thread: a short timeout on the
                # own queue avoids a spurious 'empty' right after start-up
                job = q.get(timeout=3.0) if own else q.get_nowait()
                stolen = not own
                break
            except _q.Empty:
                continue
            except (EOFError, BrokenPipeError, OSError):
                job = None
                break
        if job is None:
            break
        # device is chosen per job: CPU-preferred jobs always run on NumPy, so timing
        # tables (T7) and results never depend on which worker happened to take the job
        _DEVICE = home if (job.get("prefer") == "gpu" and not stolen) else "numpy"
        t0 = time.time()
        try:
            msg = DISPATCH[job["type"]](job, cfg)
            q_res.put((job["id"], "ok", msg, time.time() - t0))
        except Exception:
            q_res.put((job["id"], "error", traceback.format_exc(), time.time() - t0))


def run_jobs(jobs, cfg, cpu_workers=24, gpus=(), procs_per_gpu=2, log_file=None):
    import multiprocessing as mp

    if not jobs:
        return []
    ctx = mp.get_context("spawn")
    # pipe-based queues (no Manager server process: a broken Manager pipe - e.g. a
    # closed console session on Windows - used to abort the whole run)
    q_cpu, q_gpu, q_pin, q_res = ctx.Queue(), ctx.Queue(), ctx.Queue(), ctx.Queue()
    for i, j in enumerate(jobs):
        j["id"] = i
        if j.get("prefer") == "gpu" and gpus:
            (q_pin if j.get("pin") else q_gpu).put(j)
        else:
            q_cpu.put(j)
    procs = []
    for g in gpus:
        for _ in range(procs_per_gpu):
            procs.append(ctx.Process(target=_worker, args=("gpu", g, [(q_pin, True), (q_gpu, True), (q_cpu, False)],
                                                           q_res, cfg)))
    for _ in range(cpu_workers):
        procs.append(ctx.Process(target=_worker, args=("cpu", None, [(q_cpu, True), (q_gpu, False)], q_res, cfg)))
    for p in procs:
        p.start()
    try:
        from tqdm import tqdm
        bar = tqdm(total=len(jobs), smoothing=0.05)
    except ImportError:
        bar = None
    log = open(log_file, "a") if log_file else None
    results, n_err = [], 0
    import queue as _q
    done = 0
    aborted = False
    while done < len(jobs):
        try:
            jid, status, msg, el = q_res.get(timeout=30)
        except _q.Empty:
            if not any(p.is_alive() for p in procs):
                print(f"\n[runner] all workers exited with {len(jobs) - done} jobs unfinished "
                      "(crash / OOM?) - rerun to resume", flush=True)
                break
            continue
        except (EOFError, BrokenPipeError, ConnectionResetError, OSError) as exc:
            # result pipe broken (session closed, parent I/O lost): stop cleanly;
            # finished jobs are on disk and the next start resumes from them
            print(f"\n[runner] result queue broken ({exc!r}) with {len(jobs) - done} jobs unfinished "
                  "- rerun to resume", flush=True)
            aborted = True
            break
        except KeyboardInterrupt:
            print(f"\n[runner] interrupted with {len(jobs) - done} jobs unfinished - rerun to resume", flush=True)
            aborted = True
            break
        done += 1
        results.append((jid, status, msg, el))
        if status != "ok":
            n_err += 1
            print(f"\n[ERROR] job {jobs[jid]}\n{msg}", flush=True)
        if log:
            log.write(json.dumps({"job": {k: v for k, v in jobs[jid].items()}, "status": status,
                                  "msg": msg, "sec": el}) + "\n")
            log.flush()
        if bar:
            bar.update(1)
            bar.set_postfix(err=n_err)
    for p in procs:
        if aborted:
            p.terminate()
        p.join()
    if bar:
        bar.close()
    if log:
        log.close()
    return results


def configure_threads():
    """Call before importing numpy in the parent: one BLAS thread per worker."""
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(v, "1")


def detect_gpus():
    try:
        import torch
        return list(range(torch.cuda.device_count()))
    except Exception:
        return []


def main(folders, argv=None, default_stage="all"):
    import argparse

    from . import config

    ap = argparse.ArgumentParser(description="PID/FOPID optimisation experiments")
    ap.add_argument("--stage", default=default_stage, choices=["setup", "tune", "analyze", "report", "bench", "all"])
    ap.add_argument("--quick", action="store_true", help="tiny smoke-test protocol")
    ap.add_argument("--cpu-workers", type=int, default=None)
    ap.add_argument("--gpus", type=str, default=None, help="e.g. 0,1,2,3 ; 'none' for CPU only")
    ap.add_argument("--procs-per-gpu", type=int, default=2)
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--force-setup", action="store_true", help="recompute relay test, bounds and normalisation")
    ap.add_argument("--force-protocol", action="store_true", help="accept results made under another protocol")
    args = ap.parse_args(argv)
    cfg = config.get(args.quick)
    if args.runs:
        cfg["n_runs"] = args.runs
    cfg["force_setup"] = args.force_setup
    cfg["force_protocol"] = args.force_protocol
    gpus = detect_gpus() if args.gpus is None else ([] if args.gpus == "none" else [int(g) for g in args.gpus.split(",")])
    n_cores = os.cpu_count() or 4
    cpu_workers = args.cpu_workers if args.cpu_workers is not None else max(1, n_cores - len(gpus) * args.procs_per_gpu)
    print(f"[runner] studies={len(folders)} cores={n_cores} cpu_workers={cpu_workers} gpus={gpus} x{args.procs_per_gpu}"
          f" quick={args.quick}", flush=True)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if len(folders) == 1:  # single-study run: keep log/report inside the study folder
        root = os.path.abspath(folders[0])
    root = out_dir(root, cfg)
    os.makedirs(root, exist_ok=True)
    for f in folders:
        check_protocol(out_dir(f, cfg), cfg)
    log_file = os.path.join(root, "run_log.jsonl")
    stages = ["setup", "tune", "analyze", "report", "bench"] if args.stage == "all" else [args.stage]
    for stg in stages:
        t0 = time.time()
        if stg == "report":
            from .report import global_report
            global_report(root, [out_dir(f, cfg) for f in folders], cfg)
        else:
            jobs = build_jobs(folders, stg, cfg)
            if stg == "bench":
                jobs = jobs[:1]          # one device benchmark (global table)
            if stg == "tune":
                jobs = [j for j in jobs if not os.path.exists(job_out(j, cfg))]
                st_ok = [f for f in folders if os.path.exists(setup_path(out_dir(f, cfg)))]
                if len(st_ok) < len(folders):
                    raise SystemExit("[runner] run --stage setup first (setup.json missing)")
            print(f"[runner] stage={stg}: {len(jobs)} jobs", flush=True)
            n_cpu = min(cpu_workers, len(jobs))
            # the analysis job is one process per study; its Monte Carlo evaluations are
            # spread over a pool of this size (see analysis.eval_controllers_par)
            cfg["analysis_workers"] = max(1, cpu_workers // max(1, len(jobs))) if stg == "analyze" else 1
            run_jobs(jobs, cfg, cpu_workers=n_cpu, gpus=gpus if stg != "setup" else [],
                     procs_per_gpu=args.procs_per_gpu, log_file=log_file)
        print(f"[runner] stage {stg} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
