"""Build paper/facts.md: a trimmed, human-readable digest of every result table
(single source of truth for the manuscript). Numbers are copied, never computed
anew, except simple rounding."""
import csv, json, os, glob
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
T = os.path.join(R, "tables"); OUT = os.path.join(R, "paper", "facts.md")

def rd(name):
    p = os.path.join(T, name + ".csv")
    return list(csv.DictReader(open(p, encoding="utf-8"))) if os.path.exists(p) else []

def f(x, d=3):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if v != v:
        return "nan"
    if abs(v) >= 1e5 or (abs(v) < 1e-3 and v != 0):
        return f"{v:.2e}"
    return f"{v:.{d}f}".rstrip("0").rstrip(".") if abs(v) < 1 else f"{v:.{d}g}"

def table(rows, cols, d=3):
    if not rows:
        return "(missing)\n"
    s = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        s += "| " + " | ".join(f(r.get(c, ""), d) if c not in ("Controller", "Algorithm", "Type", "Case", "Variant",
                                                                 "Scenario", "Risk measure", "Statistic over plants",
                                                                 "Parameter", "Method", "+/=/-", "Budget", "Device",
                                                                 "Median CI95", "CL stable", "OBL/Levy/PS") else str(r.get(c, ""))
                               for c in cols) + " |\n"
    return s

L = []
L.append("# facts.md — single source of truth for the manuscript (auto-generated from tables/*.csv, setup.json, config.py)\n")
setup = json.load(open(os.path.join(R, "results", "setup.json")))
L.append("## Setup (results/setup.json)\n")
L.append(f"- Trim: x_eq = {[round(v, 4) for v in setup['x_eq']]} (p, N, a), u_eq = {setup['u_eq']:.4f} rad\n")
L.append(f"- Relay test: Ku = {setup['relay']['Ku']:.3f}, Pu = {setup['relay']['Pu']:.3f} s\n")
L.append(f"- ZN gains (Kp, Ki, Kd) = {[round(v, 3) for v in setup['ZN']]}; TL gains = {[round(v, 3) for v in setup['TL']]}\n")
L.append(f"- Normalisation (TL loop on nominal train): {{k: round(v, 4) for k, v in setup['norm'].items()}} = { {k: round(v, 4) for k, v in setup['norm'].items()} }\n")
L.append(f"- Bounds: {json.dumps(setup['bounds'])}\n")
L.append("- MC feasibility (from T4 captions): see T4 section\n")

L.append("\n## T10 plant parameters\n" + table(rd("T10_plant_parameters"), list(rd("T10_plant_parameters")[0].keys()) if rd("T10_plant_parameters") else []))
L.append("\n## T11 algorithm settings\n" + table(rd("T11_algorithm_settings"), list(rd("T11_algorithm_settings")[0].keys()) if rd("T11_algorithm_settings") else []))
L.append("\n## T12 bounds\n" + table(rd("T12_bounds"), list(rd("T12_bounds")[0].keys()) if rd("T12_bounds") else []))

for k in ("PID", "FOPID", "PID2F"):
    L.append(f"\n## T1 statistics ({k}), 30 runs, ref = L-SHADE\n" + table(rd(f"T1_stats_{k}"), ["Algorithm", "Mean", "Std", "Best", "Median", "Worst", "Rank", "p (Holm)", "A12", "+/=/-"], 6))
    L.append(f"\n## T7 runtime ({k})\n" + table(rd(f"T7_runtime_{k}"), ["Algorithm", "Mean time (s)", "Std (s)", "Simulations", "Device"], 4))
L.append("\n## T15 budget (curves)\n" + table(rd("T15_budget"), list(rd("T15_budget")[0].keys()), 5))
L.append("\n## T15b TRUE budget\n" + table(rd("T15b_budget_true"), list(rd("T15b_budget_true")[0].keys()), 6))
L.append("\n## T2 gains (median run)\n" + table(rd("T2_gains"), list(rd("T2_gains")[0].keys()), 4))
for scn in ("train", "test", "test_lowidle"):
    rows = rd(f"T3_performance_{scn}")
    L.append(f"\n## T3 performance, scenario {scn} (nominal plant)\n" + table(rows, list(rows[0].keys()) if rows else [], 3))
for scn in ("train", "test", "test_lowidle"):
    rows = rd(f"T4_montecarlo_{scn}")
    L.append(f"\n## T4 Monte Carlo, scenario {scn}\n" + table(rows, list(rows[0].keys()) if rows else [], 3))
    tex = os.path.join(T, f"T4_montecarlo_{scn}.tex")
    if os.path.exists(tex):
        import re
        m = re.search(r"(\d+) random plants.*?(\d+) plants without trim and (\d+) plants", open(tex, encoding="utf-8").read(), re.S)
        if m:
            L.append(f"- caption: {m.group(1)} valid plants; {m.group(2)} without trim; {m.group(3)} plant-infeasible (actuator/constraint)\n")
for scn in ("train", "test"):
    rows = rd(f"T4x_montecarlo_ood_{scn}")
    L.append(f"\n## T4x OOD Monte Carlo (box x1.3), scenario {scn}\n" + table(rows, list(rows[0].keys()) if rows else [], 3))
L.append("\n## T4r out-of-sample, all runs\n" + table(rd("T4r_outofsample_allruns"), list(rd("T4r_outofsample_allruns")[0].keys()), 5))
L.append("\n## T8 nominal vs robust\n" + table(rd("T8_nominal_vs_robust"), list(rd("T8_nominal_vs_robust")[0].keys()), 4))
L.append("\n## T5 margins\n" + table(rd("T5_margins"), list(rd("T5_margins")[0].keys()), 3))
L.append("\n## T5b robust stability\n" + table(rd("T5b_robust_stability"), list(rd("T5b_robust_stability")[0].keys()), 3))
for k in ("PID", "FOPID", "PID2F"):
    L.append(f"\n## T9 hypervolume ({k})\n" + table(rd(f"T9_hypervolume_{k}"), list(rd(f"T9_hypervolume_{k}")[0].keys()), 4))
L.append("\n## T6 ablation (for completeness; not used in the paper)\n" + table(rd("T6_ablation"), list(rd("T6_ablation")[0].keys()), 6))
L.append("\n## T14 implementability (20 ms vs 10 ms)\n" + table(rd("T14_implementability"), list(rd("T14_implementability")[0].keys()), 3))
L.append("\n## T16 weight sensitivity\n" + table(rd("T16_weight_sensitivity"), list(rd("T16_weight_sensitivity")[0].keys()), 4))
L.append("\n## T17 dt convergence\n" + table(rd("T17_dt_convergence"), list(rd("T17_dt_convergence")[0].keys()), 5))
L.append("\n## T18 box sensitivity\n" + table(rd("T18_box_sensitivity"), list(rd("T18_box_sensitivity")[0].keys()), 4))
L.append("\n## T19 device benchmark\n" + table(rd("T19_device_benchmark"), list(rd("T19_device_benchmark")[0].keys()), 3))
L.append("\n## T20 Morris\n" + table(rd("T20_morris"), list(rd("T20_morris")[0].keys()), 3))
L.append("\n## T21 OAT sensitivity (median J)\n" + table(rd("T21_oat_sensitivity"), list(rd("T21_oat_sensitivity")[0].keys()), 3))
L.append("\n## T22 noise sensitivity\n" + table(rd("T22_noise_sensitivity"), list(rd("T22_noise_sensitivity")[0].keys()), 3))
L.append("\n## T23 risk measure\n" + table(rd("T23_risk_measure"), list(rd("T23_risk_measure")[0].keys()), 4))
L.append("\n## T24 structure variants\n" + table(rd("T24_structure_variants"), list(rd("T24_structure_variants")[0].keys()), 4))
rep = os.path.join(R, "report")
for n in ("kruskal_S2", "friedman_S2", "wtl"):
    p = os.path.join(rep, n + ".csv")
    if os.path.exists(p):
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        L.append(f"\n## report/{n}\n" + table(rows, list(rows[0].keys()), 4))
# protocol
import sys; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from pidopt import config
cfg = config.get(False)
L.append("\n## Protocol (pidopt/config.py FULL)\n```\n" + json.dumps({k: v for k, v in cfg.items() if k not in ("max_batch_cpu", "max_batch_gpu")}, indent=1) + "\n```\n")
L.append("\n## Study definition (study.py build())\n- w_u=0.05, w_x=0.05, w_v=50; abs_bounds Kp 5, Ki 20, Kd 1.0; fallback [0.5,1,0.02]; relay amp 0.05, hyst 0.002, 10 s; Oustaloup (1e-3, 200 rad/s, N=5); sensitivity c_d,J,c_m,lam_off,k_e,f0; noise levels 0,0.002,0.005,0.01,0.02; MO objectives (ITAE, speed roughness); ctrl_period 10 ms; controller_period 20 ms (T14); variants no_schedule (sched=0); dt=0.002 s, T_final=15 s, Tf=0.03 s, y_band=0.01, max_delay 0.35 s, u in [0.05,1.4] rad, rate 10 rad/s; firing interval 37.5 ms; CCV sigma = 0.02 + 0.04 max(lambda-2,0).\n")
L.append("\n## Diagnostics computed during the review (scratch, not in tables)\n- Run 1 (phiP_max 0.33): 56 % of random plants violate phi*p<=0.33 at steady state on the 0.35 p.u. load; 18/32 training scenarios; Viol. 69-99 % in T4 -> constraint-dominated (archived _archive_phiP033).\n- With phiP_max 0.40: steady-state violation 1.8 % of plants; transient violation (L-SHADE-PID, train MC, 150 plants): 42 % of plants, 1.9 % of time; N<N_min never on train. test_lowidle: N<N_min for 49 % (nominal PID), 98 % (robust PID), 22 % (ZN); min speed p50 601 / 583 / 610 rpm.\n- Morris mu* (log10 J) ranking available in T20.\n")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w", encoding="utf-8").write("".join(L))
print("written", OUT, len("".join(L)), "chars")
