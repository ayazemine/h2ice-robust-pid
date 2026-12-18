"""Build paper/07_tables_figures.md: the main-text tables (condensed from tables/*.csv)
and the figure list with source files. Numbers are copied verbatim (rounded)."""
import csv, os
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); T = os.path.join(R, "tables"); OUT = os.path.join(R, "paper", "07_tables_figures.md")
def rd(n): return list(csv.DictReader(open(os.path.join(T, n + ".csv"), encoding="utf-8")))
def f(x, d=3):
    try: v = float(x)
    except (TypeError, ValueError): return str(x)
    if v != v: return "–"
    if abs(v) >= 1000: return f"{v:.0f}"
    if abs(v) < 1e-3 and v != 0: return f"{v:.1e}"
    return f"{v:.{d}f}".rstrip("0").rstrip(".") if abs(v) < 10 else f"{v:.{max(d-1,1)}f}".rstrip("0").rstrip(".")
def md(rows, cols, hdr=None):
    hdr = hdr or cols
    s = "| " + " | ".join(hdr) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows: s += "| " + " | ".join(r[c] for c in cols) + " |\n"
    return s
L = ["# Tables (main text)\n"]
# Table 1: plant parameters (from study.py / T10)
L.append("**Table 1.** Mean-value engine model: nominal parameters and uncertainty intervals (uniform, independent). Base values: 1 p.u. speed = 800 rpm, 1 p.u. torque = 100 N m.\n")
prm = [("J", "0.5", "[0.40, 0.65]", "rotational inertia (p.u. torque·s / p.u. speed)"), ("c_m", "5", "[3, 8]", "manifold filling constant (1/s)"),
       ("c_d", "1.0", "[0.8, 1.3]", "induction-to-power delay (crank revolutions)"), ("λ_off", "0", "[−0.2, 0.2]", "offset of the actual mixture from λ_cmd"),
       ("f_0", "0.10", "[0.10, 0.20]", "friction / accessory torque offset (p.u.)"), ("f_1", "0.10", "[0.08, 0.13]", "viscous friction (p.u./p.u.)"),
       ("f_2", "0.05", "fixed", "pumping / windage loss (p.u./p.u.²)"), ("k_e", "1.0", "[0.85, 1.10]", "indicated-torque gain (p.u.)"),
       ("τ_a", "20 ms", "[15, 40] ms", "throttle servo time constant"), ("a_th", "2.0", "[1.8, 2.2]", "throttle flow capacity (p.u.)"),
       ("(φp)_max", "0.40", "fixed", "abnormal-combustion limit on φ·p"), ("N_min", "0.75", "fixed", "stall limit (600 rpm)")]
L.append(md([dict(zip(("p","n","r","d"), x)) for x in prm], ["p","n","r","d"], ["Parameter","Nominal","Interval","Meaning"]))
# Table 2: optimiser comparison condensed
L.append("\n**Table 2.** Best training cost over 30 runs (median; standard deviation; rank by mean) for the nine optimisers and the three structures, and Holm-corrected Mann–Whitney p and A12 against L-SHADE (reference). Full statistics in Tables S1a–c.\n")
rows = []
algs = [r["Algorithm"] for r in rd("T1_stats_PID")]
data = {k: {r["Algorithm"]: r for r in rd(f"T1_stats_{k}")} for k in ("PID", "FOPID", "PID2F")}
for a in algs:
    row = {"a": {"Proposed": "L-SHADE+OLP", "L-SHADE+PS": "L-SHADE+PS"}.get(a, a)}
    for k in ("PID", "FOPID", "PID2F"):
        r = data[k][a]
        row[k] = f"{f(r['Median'],5)} ({float(r['Std']):.1e}); {r['Rank']}"
        row[k+"p"] = ("ref" if r["p (Holm)"] == "--" else f"{float(r['p (Holm)']):.2g} / {float(r['A12']):.2f} {r['+/=/-']}")
    rows.append(row)
L.append(md(rows, ["a","PID","PIDp","FOPID","FOPIDp","PID2F","PID2Fp"], ["Optimiser","PID median (sd); rank","p / A12","FOPID median (sd); rank","p / A12","PID2F median (sd); rank","p / A12"]))
# Table 3: gains
L.append("\n**Table 3.** Parameters of the representative (upper-median-run) controllers and of the baselines (nominal tuning without suffix, robust tuning with suffix -R; L-SHADE reference optimiser).\n")
want = ["ZN","TL","MIGO (Ms<=1.4)","L-SHADE-PID","L-SHADE-PID-R","L-SHADE-PID2F","L-SHADE-PID2F-R","L-SHADE-FOPID","L-SHADE-FOPID-R"]
g = {r["Controller"]: r for r in rd("T2_gains")}
rows = [{"c": c.replace("L-SHADE-", ""), "Kp": f(g[c]["Kp"]), "Ki": f(g[c]["Ki"]), "Kd": f(g[c]["Kd"]), "l": f(g[c]["lambda"]) if g[c]["lambda"] else "–", "m": f(g[c]["mu"]) if g[c]["mu"] else "–", "Tf": f(g[c]["Tf"]) if g[c]["Tf"] else "0.03", "b": f(g[c]["b"]) if g[c]["b"] else "1"} for c in want if c in g]
L.append(md(rows, ["c","Kp","Ki","Kd","l","m","Tf","b"], ["Controller","K_p","K_i","K_d","λ_f","μ","T_f (s)","b"]))
# Table 4: margins
L.append("\n**Table 4.** Linear margins at the nominal operating point (10 ms hold, Oustaloup and Padé states included) and sampled closed-loop stability over 30 random plants (median and maximum M_s).\n")
m5 = {r["Controller"]: r for r in rd("T5_margins")}; m5b = {r["Controller"]: r for r in rd("T5b_robust_stability")}
rows = []
for c in want:
    if c in m5:
        r = m5[c]; b = m5b.get(c)
        rows.append({"c": c.replace("L-SHADE-", ""), "GM": f(r["GM (dB)"],1), "PM": f(r["PM (deg)"],1), "Ms": f(r["Ms"],2), "Mt": f(r["Mt"],2), "wc": f(r["wc (rad/s)"],2),
                     "Msb": (f(b["Ms median"],2) + " / " + f(b["Ms max"],2)) if b else "–"})
L.append(md(rows, ["c","GM","PM","Ms","Mt","wc","Msb"], ["Controller","GM (dB)","PM (°)","M_s","M_t","ω_c (rad/s)","M_s over 30 plants (median / max)"]))
# Table 5: nominal vs robust all runs
L.append("\n**Table 5.** Out-of-sample cost of the solutions of all 30 nominal-tuned and all 30 robust-tuned runs on the same 200 unseen plants (training profile): mean over runs of the per-run mean cost and of its 95th percentile; one-sided Mann–Whitney (robust < nominal), Holm-corrected, and A12.\n")
rows = [{"m": r["Method"], "n": f(r["Nominal-tuned mean"],2), "r": f(r["Robust-tuned mean"],2), "np": f(r["Nominal P95"],2), "rp": f(r["Robust P95"],2), "p": f"{float(r['p (Holm)']):.1e}", "a": f(r["A12 (robust<nominal)"],2)} for r in rd("T8_nominal_vs_robust")]
L.append(md(rows, ["m","n","r","np","rp","p","a"], ["Optimiser–structure","Nominal mean","Robust mean","Nominal P95","Robust P95","p (Holm)","A12"]))
# Table 6: MC condensed
L.append("\n**Table 6.** Monte Carlo evaluation of the representative controllers on 1000 sampled plants per profile (plant-infeasible plants excluded: 75 training, 5 test, 0 low idle): median cost with bootstrap 95 % CI, 95th percentile, maximum, share of plants with any constraint violation, and paired Wilcoxon sign against L-SHADE-PID (+: reference better, −: reference worse, =: not distinguishable; Holm, α = 0.05). No simulation failed.\n")
want6 = ["ZN","TL","TL+FF","MIGO (Ms<=1.4)","LQI (full state)","L-SHADE-PID","L-SHADE-PID-R","L-SHADE-FOPID","L-SHADE-FOPID-R","L-SHADE-PID2F","L-SHADE-PID2F-R"]
for scn, lab in (("train","Training profile"),("test","Test profile (lean-mode switch)"),("test_lowidle","Low-idle profile (680 rpm)")):
    d = {r["Controller"]: r for r in rd(f"T4_montecarlo_{scn}")}
    rows = [{"c": c.replace("L-SHADE-", ""), "med": f(d[c]["Median J"]), "ci": d[c]["Median CI95"], "p95": f(d[c]["P95 J"],2), "mx": f(d[c]["Max J"],1), "v": f(d[c]["Viol. (%)"],1), "s": d[c]["+/=/-"]} for c in want6 if c in d]
    L.append(f"\n*{lab}*\n\n" + md(rows, ["c","med","ci","p95","mx","v","s"], ["Controller","Median J","95 % CI","P95 J","Max J","Viol. (%)","vs PID"]))
# Table 7: variants
L.append("\n**Table 7.** Fixed-gain variant (ECU λ-schedule off, re-tuned from scratch, 10 runs) against the scheduled PID (30 runs): out-of-sample mean cost of every run on the first 200 feasible plants of each profile; Mann–Whitney, Holm; A12 = P(standard < variant).\n")
rows = [{"s": r["Scenario"], "v": r["Variant"], "n": r["Runs"], "m": f(r["Mean J"]), "w": f(r["Worst J"]), "p": ("ref" if r["p vs standard (Holm)"]=="--" else f"{float(r['p vs standard (Holm)']):.2g}"), "a": r["A12"] if r["A12"]=="--" else f(r["A12"],2)} for r in rd("T24_structure_variants")]
L.append(md(rows, ["s","v","n","m","w","p","a"], ["Profile","Variant","Runs","Mean J","Worst J","p (Holm)","A12"]))
# Table 8: Morris
L.append("\n**Table 8.** Morris elementary effects of log₁₀ J over the nine uncertain parameters (12 trajectories, 6 levels; μ* = mean absolute effect, σ = standard deviation of the effects) for the nominal and robust PID and for ZN.\n")
mor = {}
for r in rd("T20_morris"): mor.setdefault(r["Parameter"], {})[r["Controller"]] = (f(r["mu*"],2), f(r["sigma"],2))
rows = [{"p": p, **{c: f"{mor[p][c][0]} / {mor[p][c][1]}" for c in ("L-SHADE-PID","L-SHADE-PID-R","ZN")}} for p in ("k_e","f0","lam_off","c_d","c_m","J","f1","tau_a","a_th") if p in mor]
L.append(md(rows, ["p","L-SHADE-PID","L-SHADE-PID-R","ZN"], ["Parameter","PID μ* / σ","PID-R μ* / σ","ZN μ* / σ"]))
L.append("\n# Figures (main text) — source files in `S2_H2ICE/figures/`\n")
figs = [("Fig. 1", "Convergence of the nine optimisers on the nominal PID problem (median and inter-quartile band of the best-so-far cost over 30 runs).", "F1_convergence_PID"),
        ("Fig. 2", "Closed-loop responses on the nominal plant for the low-idle profile: speed, throttle command, manifold pressure, load torque and λ.", "F3_response_test_lowidle"),
        ("Fig. 3", "Distribution of the out-of-sample cost over the sampled plants (violin plots, log scale): (a) training profile, (b) low-idle profile.", "F4_montecarlo_train, F4_montecarlo_test_lowidle"),
        ("Fig. 4", "Bode and Nyquist plots of the loop transfer functions at the nominal operating point with the M_s = 1.4 and 2.0 circles.", "F5_bode_nyquist"),
        ("Fig. 5", "Pooled Pareto fronts (ITAE versus speed roughness, normalised) with knee points and the single-objective designs, PID2F.", "F6_pareto_PID2F (PID, FOPID in Supplementary)"),
        ("Fig. 6", "Out-of-sample mean cost of all nominal-tuned and robust-tuned runs (box plots).", "F11_nominal_vs_robust"),
        ("Fig. 7", "Morris μ* of log₁₀ J per uncertain parameter and controller.", "F12_morris_mustar"),
        ("Fig. 8", "One-at-a-time sensitivity to the indicated-torque gain k_e (median and IQR over 10 disturbance realisations).", "F8_sensitivity_k_e")]
L.append(md([{"n": a, "c": b, "f": c} for a, b, c in figs], ["n","c","f"], ["Figure","Caption","File"]))
L.append("\nSupplementary material: Tables S1–S24 = tables/T1…T24 (CSV and LaTeX), Figures S1–S12 = figures/F1…F12, report/ (Kruskal–Wallis, Friedman, CD diagrams).\n")
open(OUT, "w", encoding="utf-8").write("\n".join(L)); print("written", OUT)
