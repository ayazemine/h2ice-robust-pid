"""Graphical abstract / framework figure for the S2 H2-ICE idle-speed paper.

Every number drawn here is taken from the result tables (T8, T4 low idle, T24, T2)
and every curve from a closed-loop simulation of the tuned controllers on the
low-idle profile (see paper/tools/ga_traces.py).  Output:
  paper/graphical_abstract.{pdf,png,svg}   (Elsevier size: 13.3 x 5.3 in, 2.5:1)
  figures/F0_framework.{pdf,png}            (same drawing, used as Fig. 1)
"""
import os, sys, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Ellipse,
                                Polygon, PathPatch, Arc)
from matplotlib.path import Path
import matplotlib.lines as mlines

S = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "ga_traces.npz")

# ----------------------------------------------------------------- palette / style
NAVY = "#17324d"; TEAL = "#1b7f79"; ORANGE = "#d1495b"; AMBER = "#e9a23b"; GREY = "#6b7280"
LIGHT = "#f3f5f7"; INK = "#222222"; STEEL = "#9aa5b1"; H2 = "#2a6f97"
plt.rcParams.update({"font.family": "Arial", "font.size": 8.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "pdf.fonttype": 42,
                     "svg.fonttype": "none", "mathtext.fontset": "custom",
                     "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})

# ----------------------------------------------------------------- data
gains = {r["Controller"]: r for r in csv.DictReader(open(os.path.join(S, "tables", "T2_gains.csv")))}
t8 = {r["Method"]: r for r in csv.DictReader(open(os.path.join(S, "tables", "T8_nominal_vs_robust.csv")))}
t4l = {r["Controller"]: r for r in csv.DictReader(open(os.path.join(S, "tables", "T4_montecarlo_test_lowidle.csv")))}
t24 = list(csv.DictReader(open(os.path.join(S, "tables", "T24_structure_variants.csv"))))
nom = {k: float(t8[f"L-SHADE-{k}"]["Nominal-tuned mean"]) for k in ("PID", "FOPID", "PID2F")}
rob = {k: float(t8[f"L-SHADE-{k}"]["Robust-tuned mean"]) for k in ("PID", "FOPID", "PID2F")}
viol = {"PID-R": float(t4l["L-SHADE-PID-R"]["Viol. (%)"]), "PID2F-R": float(t4l["L-SHADE-PID2F-R"]["Viol. (%)"]),
        "PID": float(t4l["L-SHADE-PID"]["Viol. (%)"]), "FOPID-R": float(t4l["L-SHADE-FOPID-R"]["Viol. (%)"])}
sched = {r["Scenario"] + "|" + r["Variant"]: float(r["Mean J"]) for r in t24}
d = np.load(TR)

fig = plt.figure(figsize=(13.3, 5.32))
fig.patch.set_facecolor("white")

def fig_text(x, y, s, **kw):
    kw.setdefault("transform", fig.transFigure)
    return fig.text(x, y, s, **kw)

def panel_box(x0, y0, w, h, title, letter):
    ax = fig.add_axes([x0, y0, w, h]); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.02", transform=ax.transAxes,
                                fc=LIGHT, ec="#d5dbe1", lw=0.8, clip_on=False))
    fig_text(x0 + 0.012, y0 + h - 0.045, letter, fontsize=11, fontweight="bold", color=NAVY, va="center")
    fig_text(x0 + 0.040, y0 + h - 0.045, title, fontsize=10, fontweight="bold", color=NAVY, va="center")
    return ax

def arrow_fig(x0, y0, x1, y1, color=NAVY, lw=1.4, style="-|>", ms=12, cs="arc3,rad=0"):
    a = FancyArrowPatch((x0, y0), (x1, y1), transform=fig.transFigure, arrowstyle=style, mutation_scale=ms,
                        color=color, lw=lw, connectionstyle=cs, shrinkA=0, shrinkB=0, clip_on=False)
    fig.patches.append(a)

# ----------------------------------------------------------------- title band
fig_text(0.5, 0.955, "Scenario-based robust tuning of PID-type idle-speed controllers for a lean-burn hydrogen engine",
         ha="center", va="center", fontsize=13.5, fontweight="bold", color=NAVY)
fig_text(0.5, 0.905, "Mean-value H$_2$-ICE model with λ-dependent torque gain, λ-dependent cycle-to-cycle variation, "
         "speed-dependent induction-to-power delay and an abnormal-combustion limit · 9 uncertain parameters · 10 ms ECU task",
         ha="center", va="center", fontsize=8.6, color=GREY)

TOP = 0.855; BOT = 0.10; H = TOP - BOT
# ================================================================= Panel A: engine + loop
axA = panel_box(0.012, BOT, 0.300, H, "Plant and control loop", "A")
ax = fig.add_axes([0.018, BOT + 0.012, 0.288, H - 0.07]); ax.axis("off")
ax.set_xlim(0, 10.6); ax.set_ylim(0, 10); ax.set_aspect("equal", adjustable="box", anchor="C")

def tube(x0, y0, x1, y1, w=0.5, fc="#dfe6ee", ec=NAVY):
    ax.add_patch(Rectangle((x0, y0 - w / 2), x1 - x0, w, fc=fc, ec=ec, lw=0.9, zorder=2))

# ---- intake runner, throttle, H2 port injector
yr = 7.3
tube(0.5, yr, 4.1, yr)
ax.add_patch(Ellipse((1.6, yr), 0.13, 0.56, angle=25, fc=NAVY, ec=NAVY, zorder=4))
ax.plot([1.6, 1.6], [yr - 0.6, yr + 0.6], color=NAVY, lw=0.6, zorder=3)
ax.text(1.6, yr + 0.75, "throttle", ha="center", va="bottom", fontsize=7.0, color=NAVY)
ax.annotate("", xy=(1.15, yr), xytext=(0.15, yr), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9))
ax.text(0.2, yr + 0.5, "air", ha="left", va="bottom", fontsize=6.8, color=GREY)
ax.text(2.9, yr - 0.45, "manifold $p$", ha="center", va="top", fontsize=6.9, color=NAVY)
ax.add_patch(Polygon([[3.15, 8.75], [3.55, 8.75], [3.45, yr + 0.3], [3.25, yr + 0.3]], closed=True, fc=H2, ec=H2, zorder=5))
for k in range(3):
    ax.plot([3.35, 3.65 + 0.15 * k], [yr + 0.25, yr - 0.2 - 0.12 * k], color=H2, lw=0.6, zorder=5)
ax.text(3.35, 8.9, "H$_2$ injector", ha="center", va="bottom", fontsize=7.0, color=H2)
# ---- head, block, liner, valves, spark plug, exhaust
ax.add_patch(Rectangle((4.1, 6.6), 1.9, 1.5, fc="#c9d3dd", ec=NAVY, lw=0.9, zorder=2))
ax.add_patch(Rectangle((4.1, 4.0), 1.9, 2.6, fc="none", ec=NAVY, lw=0.9, zorder=2))
ax.add_patch(Rectangle((4.35, 4.0), 1.4, 2.6, fc="white", ec=NAVY, lw=1.1, zorder=3))
ax.add_patch(Polygon([[4.45, 6.6], [4.9, 6.6], [4.675, 6.85]], closed=True, fc=NAVY, ec=NAVY, zorder=4))
ax.add_patch(Polygon([[5.2, 6.6], [5.65, 6.6], [5.425, 6.85]], closed=True, fc=NAVY, ec=NAVY, zorder=4))
ax.plot([4.675, 4.675], [6.85, yr], color=NAVY, lw=0.8, zorder=4); ax.plot([5.425, 5.425], [6.85, yr], color=NAVY, lw=0.8, zorder=4)
ax.plot([5.05, 5.05], [6.75, 8.1], color=AMBER, lw=1.5, zorder=4); ax.plot([5.05, 5.05], [8.1, 8.55], color=NAVY, lw=0.8)
ax.plot([4.92, 5.18], [6.65, 6.65], color=AMBER, lw=1.1)
ax.text(5.05, 8.65, "spark", ha="center", va="bottom", fontsize=6.8, color=GREY)
tube(6.0, yr, 7.3, yr, fc="#e8e0d8")
ax.annotate("", xy=(7.9, yr), xytext=(7.35, yr), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9))
ax.text(7.2, yr + 0.5, "exhaust", ha="center", va="bottom", fontsize=6.8, color=GREY)
# ---- piston, connecting rod, crank
piston_y = 5.0
ax.add_patch(Rectangle((4.4, piston_y), 1.3, 0.65, fc="#8d99a6", ec=NAVY, lw=0.8, zorder=4))
crank_c = (5.05, 2.95); rc = 0.7; ang = np.deg2rad(60)
pin = (crank_c[0] + rc * np.cos(ang), crank_c[1] + rc * np.sin(ang))
ax.plot([5.05, pin[0]], [piston_y + 0.1, pin[1]], color=NAVY, lw=2.0, solid_capstyle="round", zorder=3)
ax.add_patch(Circle(crank_c, rc, fc="none", ec=NAVY, lw=0.9, ls=(0, (2, 1.5)), zorder=2))
ax.add_patch(Circle(crank_c, 0.2, fc=NAVY, ec=NAVY, zorder=4)); ax.add_patch(Circle(pin, 0.12, fc=NAVY, zorder=4))
ax.plot([crank_c[0], pin[0]], [crank_c[1], pin[1]], color=NAVY, lw=1.5, zorder=3)
ax.add_patch(Arc(crank_c, 2.1, 2.1, theta1=205, theta2=325, color=TEAL, lw=1.1, zorder=2))
ax.annotate("", xy=(crank_c[0] + 1.05 * np.cos(np.deg2rad(330)), crank_c[1] + 1.05 * np.sin(np.deg2rad(330))),
            xytext=(crank_c[0] + 1.05 * np.cos(np.deg2rad(318)), crank_c[1] + 1.05 * np.sin(np.deg2rad(318))),
            arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.0))
ax.text(6.35, 3.25, "speed $N$", ha="left", va="center", fontsize=7.4, color=TEAL, fontweight="bold")
ax.annotate("", xy=(5.85, 2.55), xytext=(6.45, 2.55), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9))
ax.text(6.5, 2.55, "load $T_L$ (A/C, pump)", ha="left", va="center", fontsize=6.6, color=GREY)
# ---- uncertain-parameter box (right)
ax.add_patch(FancyBboxPatch((6.5, 4.4), 3.9, 1.95, boxstyle="round,pad=0.06,rounding_size=0.15", fc="white", ec=STEEL, lw=0.8, zorder=3))
ax.text(8.45, 6.05, "9 uncertain parameters", ha="center", va="center", fontsize=7.0, fontweight="bold", color=NAVY)
ax.text(8.45, 5.55, "$J,\\ c_m,\\ c_d,\\ \\lambda_{off},\\ f_0,\\ f_1,$", ha="center", va="center", fontsize=6.9, color=INK)
ax.text(8.45, 5.1, "$k_e,\\ \\tau_a,\\ a_{th}$  (uniform box)", ha="center", va="center", fontsize=6.9, color=INK)
ax.text(8.45, 4.65, "+ CCV and mixture noise", ha="center", va="center", fontsize=6.6, color=GREY)
# ---- ECU / controller box and loop
ax.add_patch(FancyBboxPatch((0.4, 3.3), 3.1, 2.25, boxstyle="round,pad=0.08,rounding_size=0.18", fc="white", ec=NAVY, lw=1.0, zorder=3))
ax.text(1.95, 5.2, "ECU, 10 ms task", ha="center", va="center", fontsize=7.4, fontweight="bold", color=NAVY)
ax.text(1.95, 4.65, "PID · PID2F · FOPID", ha="center", va="center", fontsize=7.6, color=NAVY)
ax.text(1.95, 4.15, "λ gain schedule 1/$g(\\lambda_{cmd})$", ha="center", va="center", fontsize=6.6, color=GREY)
ax.text(1.95, 3.65, "$r$ = 800 rpm / 680 rpm", ha="center", va="center", fontsize=6.6, color=GREY)
ax.plot([1.6, 1.6], [5.6, yr - 0.6], color=NAVY, lw=1.0, zorder=1)
ax.annotate("", xy=(1.6, yr - 0.55), xytext=(1.6, 6.2), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.0))
ax.text(1.25, 6.3, "$u$", ha="center", va="center", fontsize=8, color=NAVY)
ax.plot([5.05, 5.05, 1.95, 1.95], [2.2, 2.0, 2.0, 2.6], color=TEAL, lw=1.0, zorder=1)
ax.add_patch(Circle((5.05, 2.2), 0.07, fc=TEAL, ec=TEAL, zorder=5))
ax.annotate("", xy=(1.95, 3.25), xytext=(1.95, 2.5), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.0))
ax.text(2.15, 2.75, "$N$ measured", ha="left", va="center", fontsize=6.6, color=TEAL)
# ---- model lines (bottom strip)
ax.text(0.3, 1.45, "$T_i = k_e\\,g(\\lambda)\\,\\eta_v\\,p(t-\\tau_d)\\,(1+\\varepsilon_{ccv})$,   $g(\\lambda)$ falls with λ,   $\\tau_d \\propto 1/N$",
        fontsize=6.8, color=INK, va="center")
ax.text(0.3, 0.85, "$\\sigma_{ccv} = 0.02 + 0.04\\,\\max(\\lambda-2,\\,0)$  (CCV grows with leanness)", fontsize=6.8, color=INK, va="center")
ax.text(0.3, 0.25, "constraints:  $\\phi\\,p \\leq 0.40$ (abnormal combustion),   $N \\geq 600$ rpm (stall)", fontsize=6.8, color=ORANGE, va="center")

# ================================================================= Panel B: framework
axB = panel_box(0.325, BOT, 0.320, H, "Tuning and validation framework", "B")
bx0, bw = 0.325, 0.320

def flow_box(cx, cy, w, h, lines, fc="white", ec=NAVY, title=None, lw=1.0, fs=7.6):
    fig.patches.append(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.008",
                                      transform=fig.transFigure, fc=fc, ec=ec, lw=lw, clip_on=False))
    y = cy + h / 2 - 0.022
    if title:
        fig_text(cx, y, title, ha="center", va="center", fontsize=fs + 0.6, fontweight="bold", color=ec); y -= 0.034
    for ln in lines:
        fig_text(cx, y, ln, ha="center", va="center", fontsize=fs, color=INK); y -= 0.030

# row 1: two tuning formulations side by side
cxL, cxR = bx0 + 0.085, bx0 + 0.235
yr1 = 0.710
flow_box(cxL, yr1, 0.135, 0.125, ["single plant", "$J(\\theta;\\,p_{nom})$"], ec=GREY, title="Nominal tuning")
flow_box(cxR, yr1, 0.148, 0.125, ["32 sampled plants", "$\\mathrm{mean}+\\sigma$ · CVaR · worst"], ec=TEAL, lw=1.3,
         title="Scenario-based robust")
# row 2: optimiser
yr2 = 0.535
flow_box(bx0 + bw / 2, yr2, 0.285, 0.105,
         ["L-SHADE (reference), DE, PSO, CMA-ES, GWO, WOA, HHO + 2 variants",
          "equal budget, 30 runs, controller runs at the 10 ms ECU period"], title="Population-based optimiser")
arrow_fig(cxL, yr1 - 0.0625, cxL + 0.03, yr2 + 0.0525, color=GREY)
arrow_fig(cxR, yr1 - 0.0625, cxR - 0.03, yr2 + 0.0525, color=TEAL)
# row 3: controllers
yr3 = 0.385
flow_box(bx0 + bw / 2, yr3, 0.285, 0.105,
         ["PID (3 par.) · PID2F: set-point weight + tuned filter (5) · FOPID (5)",
          "baselines: relay ZN/TL, $M_s \\leq 1.4$ design, LQI, feedforward"], title="Tuned controllers")
arrow_fig(bx0 + bw / 2, yr2 - 0.0525, bx0 + bw / 2, yr3 + 0.0525)
# row 4: validation
yr4 = 0.225
flow_box(bx0 + bw / 2, yr4, 0.285, 0.105, fc="#eaf4f3", ec=TEAL, lw=1.3,
         lines=["1000 unseen plants × 3 profiles (lean-mode switch, 680 rpm low idle)",
                "paired Wilcoxon + Holm, $A_{12}$, Morris screening, 8 ablations"],
         title="Out-of-sample validation")
arrow_fig(bx0 + bw / 2, yr3 - 0.0525, bx0 + bw / 2, yr4 + 0.0525)

# ================================================================= Panel C: findings
axC = panel_box(0.658, BOT, 0.330, H, "Findings on 1000 unseen plants", "C")
# C1: bar chart nominal vs robust
axb = fig.add_axes([0.700, BOT + 0.47, 0.115, H - 0.56])
ks = ["PID", "FOPID", "PID2F"]; xk = np.arange(3); wbar = 0.36
axb.bar(xk - wbar / 2, [nom[k] for k in ks], wbar, color=STEEL, label="nominal tuning", lw=0)
axb.bar(xk + wbar / 2, [rob[k] for k in ks], wbar, color=TEAL, label="robust tuning", lw=0)
for i, k in enumerate(ks):
    axb.text(i + wbar / 2, rob[k] + 0.35, f"{100 * rob[k] / nom[k]:.0f} %", ha="center", va="bottom", fontsize=7.2, color=TEAL, fontweight="bold", bbox=dict(fc="white", ec="none", pad=0.6))
axb.set_xticks(xk); axb.set_xticklabels(ks, fontsize=7.4); axb.set_ylim(0, 14.5)
axb.set_ylabel("mean cost $J$", fontsize=7.4); axb.tick_params(labelsize=7, length=2)
for s in ("top", "right"): axb.spines[s].set_visible(False)
axb.set_title("Out-of-sample cost, 30 runs ($A_{12}$ = 1.0)", fontsize=7.8, color=NAVY, pad=4)
axb.legend(fontsize=6.6, frameon=False, loc="upper right", handlelength=1.0, borderpad=0.1, labelspacing=0.2)
# C2: low-idle traces
axt = fig.add_axes([0.848, BOT + 0.47, 0.130, H - 0.56])
def band(label, color, ls="-"):
    key = f"test_lowidle|unc|{label}"
    t = d[key + "|t"]; y = d[key + "|y"][:, 0, :] * 800.0; v = d[key + "|valid"]
    y = y[:, v]
    lo, hi, med = np.percentile(y, 5, axis=1), np.percentile(y, 95, axis=1), np.median(y, axis=1)
    axt.fill_between(t, lo, hi, color=color, alpha=0.18, lw=0)
    axt.plot(t, med, color=color, lw=1.2, ls=ls, label=label)
tt = d["test_lowidle|unc|PID-R|t"]; rr = d["test_lowidle|unc|PID-R|r"].reshape(len(tt), -1)[:, 0] * 800
band("PID-R", STEEL); band("PID2F-R", TEAL)
axt.plot(tt, rr, color=INK, lw=0.7, ls=":", label="reference")
axt.axhline(600, color=ORANGE, lw=0.9, ls="--"); axt.text(0.3, 606, "stall limit", ha="left", va="bottom", fontsize=6.4, color=ORANGE)
axt.set_xlim(0, 15); axt.set_ylim(520, 830); axt.tick_params(labelsize=7, length=2)
axt.set_xlabel("time (s)", fontsize=7.2, labelpad=1); axt.set_ylabel("speed (rpm)", fontsize=7.2, labelpad=1)
for s in ("top", "right"): axt.spines[s].set_visible(False)
axt.set_title("680 rpm low idle, 0.28 p.u. load step", fontsize=7.8, color=NAVY, pad=4)
axt.legend(fontsize=6.3, frameon=False, loc="upper right", handlelength=1.2, borderpad=0.1, labelspacing=0.15, ncol=1)
axt.text(0.03, 0.03, f"stall violations: PID-R {viol['PID-R']:.0f} %, PID2F-R {viol['PID2F-R']:.0f} %",
         transform=axt.transAxes, fontsize=6.4, color=ORANGE, va="bottom")
# C3: text findings
cx = 0.672; y = BOT + 0.40
def finding(y, head, body, color):
    fig_text(cx, y, "▪", fontsize=8, color=color, va="center")
    fig_text(cx + 0.013, y, head, fontsize=7.9, fontweight="bold", color=color, va="center")
    fig_text(cx + 0.013, y - 0.033, body, fontsize=7.2, color=INK, va="center")
finding(y, "Robust tuning: out-of-sample mean cost falls to 34–41 % of the nominal value",
        "every robust run beats every nominal run; the risk measure changes the tail by a few per cent", TEAL)
finding(y - 0.085, "Structure: only the robust 2-DOF PID survives the 680 rpm operating point",
        f"stall-limit violations at 680 rpm: PID-R {viol['PID-R']:.0f} %, FOPID-R {viol['FOPID-R']:.0f} %, PID2F-R {viol['PID2F-R']:.0f} %", NAVY)
finding(y - 0.170, "λ gain schedule lowers performance when CCV grows with λ",
        f"cost with / without schedule: lean-mode test {sched['test|standard']:.3f} / {sched['test|no_schedule']:.3f}, "
        f"low idle {sched['test_lowidle|standard']:.2f} / {sched['test_lowidle|no_schedule']:.2f}", ORANGE)
finding(y - 0.255, "Optimiser: six algorithms reach the same optimum within $10^{-6}$",
        "the tuning formulation and the controller structure decide, not the search algorithm", GREY)

# panel connectors
arrow_fig(0.312, 0.48, 0.325, 0.48, color=NAVY, ms=14, lw=1.6)
arrow_fig(0.645, 0.48, 0.658, 0.48, color=NAVY, ms=14, lw=1.6)
# footer
fig_text(0.5, 0.045, "Nine-parameter uncertainty box · 32 training scenarios · 3 operating profiles · 1000 Monte Carlo plants per profile · "
         "paired non-parametric statistics with Holm correction", ha="center", va="center", fontsize=7.6, color=GREY)

OUT = os.path.join(S, "paper")
for ext in ("pdf", "png", "svg"):
    fig.savefig(os.path.join(OUT, f"graphical_abstract.{ext}"), dpi=600 if ext == "png" else None, facecolor="white")
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(S, "figures", f"F0_framework.{ext}"), dpi=600 if ext == "png" else None, facecolor="white")
print("written", OUT)
