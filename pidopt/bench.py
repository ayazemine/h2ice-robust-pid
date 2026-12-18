"""Device benchmark (T19): wall-clock time of one batched cost evaluation on
NumPy (one CPU core) and PyTorch (CPU / CUDA) for increasing batch sizes, and
the numerical agreement of the two backends on identical candidates. Answers
"is the GPU actually faster for these batch sizes?" with measured numbers."""
from __future__ import annotations

import os
import time

import numpy as np

from .backend import make_backend
from .objective import Objective
from .tables import write_table


def _time_call(fn, X, reps=2):
    fn(X[:2])  # warm-up (CUDA context, allocator)
    best = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        J = fn(X)
        best = min(best, time.perf_counter() - t0)
    return best, J


def device_benchmark(folder, cfg, device):
    from .runner import get_scenarios, load_setup, load_study, out_dir

    study = load_study(folder)
    root = out_dir(study.folder, cfg)
    setup = load_setup(root)
    sc = get_scenarios(study, "robust", cfg)
    lb = np.array(setup["bounds"]["PID"]["lb"])
    ub = np.array(setup["bounds"]["PID"]["ub"])
    rng = np.random.default_rng(0)
    devices = ["numpy"]
    try:
        import torch
        devices.append("torch:cpu")
        if torch.cuda.is_available():
            devices.append("torch:cuda:0")
    except Exception:  # noqa: BLE001
        pass
    rows = []
    ref_J = {}
    for n_cand in (1, 8, 64, 512):
        X = lb + rng.random((n_cand, len(lb))) * (ub - lb)
        for dev in devices:
            be = make_backend(dev)
            obj = Objective(study, "PID", sc, be, setup["norm"], max_batch=10 ** 7, risk="mean")
            try:
                sec, J = _time_call(obj, X)
            except Exception as exc:  # noqa: BLE001
                rows.append({"Device": dev, "Batch (sims)": n_cand * sc.K, "Time (s)": np.nan,
                             "ms / simulation": np.nan, "max rel. diff vs NumPy": str(exc)[:40]})
                continue
            if dev == "numpy":
                ref_J[n_cand] = J
            diff = float(np.max(np.abs(J - ref_J[n_cand]) / np.maximum(np.abs(ref_J[n_cand]), 1e-12)))
            rows.append({"Device": dev, "Batch (sims)": n_cand * sc.K, "Time (s)": sec,
                         "ms / simulation": 1e3 * sec / (n_cand * sc.K), "max rel. diff vs NumPy": diff})
    tab = os.path.join(root, "tables")
    write_table(rows, ["Device", "Batch (sims)", "Time (s)", "ms / simulation", "max rel. diff vs NumPy"],
                os.path.join(tab, "T19_device_benchmark"),
                caption=f"{study.title}: time of one batched cost evaluation per backend and batch size "
                        f"(robust objective, K={sc.K} scenarios) and agreement with NumPy (float64).",
                label=f"tab:{study.key}_bench")
    return f"bench {study.key}: {len(rows)} rows ({', '.join(devices)})"
