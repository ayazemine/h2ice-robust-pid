"""Re-draw the Monte Carlo cost distributions (Fig. 5 / Fig. S4) from the cached
evaluations in results/cache (no simulation), including the robust PID2F
controller that the pipeline subset omitted. Output: figures/F4_montecarlo_<scn>_paper.{pdf,png}"""
import os, sys, glob, json
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from pidopt import plotting as P
from pidopt.runner import load_study
from pidopt.objective import scenario_cost

S = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
study = load_study(S)
norm = json.load(open(os.path.join(S, "results", "setup.json")))["norm"]
P.HIGHLIGHT = "L-SHADE"; P.setup_style()
ORDER = ["ZN", "TL", "MIGO (Ms<=1.4)", "LQI (full state)", "TL+FF", "L-SHADE-PID", "L-SHADE-PID-R",
         "L-SHADE-FOPID", "L-SHADE-FOPID-R", "L-SHADE-PID2F", "L-SHADE-PID2F-R"]
SHORT = {"MIGO (Ms<=1.4)": "MIGO", "LQI (full state)": "LQI", "L-SHADE-PID": "PID", "L-SHADE-PID-R": "PID-R",
         "L-SHADE-FOPID": "FOPID", "L-SHADE-FOPID-R": "FOPID-R", "L-SHADE-PID2F": "PID2F", "L-SHADE-PID2F-R": "PID2F-R"}
for scn in ("train", "test", "test_lowidle"):
    files = sorted((f for f in glob.glob(os.path.join(S, "results", "cache", f"T4_montecarlo_{scn}_*.npz"))
                    if os.path.basename(f)[len(f"T4_montecarlo_{scn}_"):].count("_") == 0), key=os.path.getmtime)
    d = np.load(files[-1], allow_pickle=True)["data"].item()
    vd = {}
    for l in ORDER:
        m = d[l]
        mm = {k: (np.atleast_2d(v) if isinstance(v, np.ndarray) else v) for k, v in m.items() if k != "traces"}
        vd[SHORT.get(l, l)] = scenario_cost(study, mm, norm)[0]
    P.violin(vd, os.path.join(S, "figures", f"F4_montecarlo_{scn}_paper"), "cost J (out-of-sample)")
    med = {k: float(np.median(v)) for k, v in vd.items()}
    print(scn, os.path.basename(files[-1]), {k: round(v, 3) for k, v in med.items()})
