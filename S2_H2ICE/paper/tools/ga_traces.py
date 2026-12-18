"""Simulate real closed-loop traces for the graphical abstract (nominal + sampled plants,
low-idle profile and training profile) and save them to npz."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from pidopt.runner import load_study
from pidopt.simulate import make_scenarios, simulate
from pidopt.backend import make_backend

S = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
study = load_study(S)
pl = study.plant
be = make_backend("numpy")
import csv
gains = {r["Controller"]: r for r in csv.DictReader(open(os.path.join(S, "tables", "T2_gains.csv")))}
def th(label):
    r = gains[label]
    if r["Type"] == "PID":
        return "PID", [float(r["Kp"]), float(r["Ki"]), float(r["Kd"])]
    if r["Type"] == "PID2F":
        return "PID2F", [float(r["Kp"]), float(r["Ki"]), float(r["Kd"]), float(r["Tf"]), float(r["b"])]
    return "FOPID", [float(r["Kp"]), float(r["Ki"]), float(r["Kd"]), float(r["lambda"]), float(r["mu"])]

ctrls = {"PID (nominal)": th("L-SHADE-PID"), "PID-R": th("L-SHADE-PID-R"),
         "PID2F-R": th("L-SHADE-PID2F-R"), "FOPID-R": th("L-SHADE-FOPID-R")}
out = {}
for scn, K, unc in [("test_lowidle", 1, False), ("test_lowidle", 40, True), ("train", 1, False), ("train", 40, True)]:
    sc = make_scenarios(pl, scn, K=K, seed=12345, uncertain=unc, check_traj=True)
    for lab, (kind, theta) in ctrls.items():
        m = simulate(pl, sc, kind, np.array([theta]), be, oust=study.oust, record=True, ctrl_period=study.ctrl_period)
        tr = m["traces"]
        key = f"{scn}|{'unc' if unc else 'nom'}|{lab}"
        out[key + "|t"] = tr["t"]
        out[key + "|r"] = tr["r"]
        out[key + "|y"] = tr["y"]          # (T, K)
        out[key + "|u"] = tr["u"]
        out[key + "|TL"] = tr["TL"]
        out[key + "|lam"] = tr["lam"]
        out[key + "|p"] = tr["p"]
        out[key + "|valid"] = np.asarray(sc.valid)
        print(key, tr["y"].shape, "valid", int(np.sum(sc.valid)), "min N", float(np.min(tr["y"]) * 800))
np.savez(os.path.join(os.path.dirname(__file__), "ga_traces.npz"), **out)
print("saved")
