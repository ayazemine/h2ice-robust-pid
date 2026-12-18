"""Block diagram of the implemented idle-speed loop: PID / PID2F / FOPID controller
(derivative on measurement, set-point weight, tuned filter, fractional orders),
ECU gain schedule 1/g(lambda_cmd), nominal-model trim + optional feedforward,
10 ms ZOH, rate limit + saturation with conditional anti-windup, throttle servo,
H2-ICE mean-value model with delay, CCV and load.  Output: figures/F0b_block_diagram.{pdf,png}"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

S = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
NAVY = "#17324d"; TEAL = "#1b7f79"; ORANGE = "#d1495b"; GREY = "#6b7280"; LIGHT = "#f3f5f7"; INK = "#222222"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "pdf.fonttype": 42, "mathtext.fontset": "custom",
                     "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})

fig, ax = plt.subplots(figsize=(7.6, 4.3))
ax.set_xlim(0, 106); ax.set_ylim(0, 60); ax.axis("off")

def box(x, y, w, h, lines, ec=NAVY, fc="white", lw=1.0, fs=7.6, r=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=3))
    step = h / (len(lines) + 1); yy = y + h - step
    for ln in lines:
        ax.text(x + w / 2, yy, ln, ha="center", va="center", fontsize=fs, color=INK, zorder=4); yy -= step

def arrow(x0, y0, x1, y1, color=NAVY, lw=1.0, ms=9):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, zorder=2, shrinkA=0, shrinkB=0))

def line(pts, color=NAVY, lw=1.0):
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=lw, zorder=2, solid_capstyle="round", solid_joinstyle="round")

def dot(x, y, color=TEAL):
    ax.add_patch(Circle((x, y), 0.5, fc=color, ec=color, zorder=4))

def sumnode(x, y, signs, r=1.6):
    ax.add_patch(Circle((x, y), r, fc="white", ec=NAVY, lw=1.0, zorder=3))
    ax.text(x, y, "Σ", ha="center", va="center", fontsize=8, color=NAVY, zorder=4)
    for (dx, dy, sg) in signs:
        ax.text(x + dx, y + dy, sg, ha="center", va="center", fontsize=7.5, color=NAVY, zorder=4)

def note(x, y, s, fs=6.0, ha="center", color=GREY):
    ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color=color, zorder=4)

# ------------------------------------------------------------ controller region
ax.add_patch(FancyBboxPatch((3, 9), 60, 46, boxstyle="round,pad=0,rounding_size=1.2", fc=LIGHT, ec="#d5dbe1", lw=0.8, zorder=0))
ax.text(5, 53, "ECU controller task, 10 ms", fontsize=8.2, fontweight="bold", color=NAVY, va="center")
ax.text(32, 53, "PID (3 par.)  ·  PID2F (5 par.)  ·  FOPID (5 par.)", fontsize=7.4, color=GREY, va="center")

# ---- reference, set-point weight, proportional branch (y = 45)
yP, yI, yD = 45, 31, 17
ax.text(2.2, yP, "$r$", ha="right", va="center", fontsize=9, color=NAVY); arrow(2.5, yP, 7.5, yP)
box(7.5, yP - 2.8, 8.5, 5.6, ["$b$"], fs=8.5)
note(11.75, yP + 5.6, "set-point weight", fs=6.2); note(11.75, yP + 3.9, "PID, FOPID: $b$ = 1 · PID2F: tuned")
arrow(16, yP, 19.4, yP); sumnode(21, yP, [(-1.4, 2.3, "+"), (1.9, -2.3, "−")])
arrow(22.6, yP, 29, yP); box(29, yP - 2.8, 10, 5.6, ["$K_p$"], fs=8.5)
# ---- integral branch on e = r − y
ax.text(2.2, yI, "$r$", ha="right", va="center", fontsize=9, color=NAVY); arrow(2.5, yI, 19.4, yI)
sumnode(21, yI, [(-1.4, 2.3, "+"), (1.9, -2.3, "−")])
ax.text(25.5, yI + 1.8, "$e$", ha="center", va="center", fontsize=8.5, color=NAVY)
arrow(22.6, yI, 29, yI); box(29, yI - 2.8, 10, 5.6, ["$K_i\\,/\\,s^{\\lambda}$"], fs=8.5)
note(22.6, yI - 4.7, "PID, PID2F: λ = 1 · FOPID: λ tuned", fs=5.8, ha="left")
# ---- derivative branch on −y
box(29, yD - 2.8, 10, 5.6, ["$\\dfrac{K_d\\,s^{\\mu}}{T_f s+1}$"], fs=8.0)
note(46, yD - 4.8, "derivative on −y · PID: μ = 1, $T_f$ = 30 ms", fs=5.8)
note(46, yD - 6.7, "PID2F: μ = 1, $T_f$ tuned · FOPID: μ tuned, $T_f$ = 30 ms", fs=5.8)
# ---- measurement path (teal): along the bottom, up into the three branches
line([(97, 18), (97, 4), (17, 4), (17, yP - 6), (21, yP - 6), (21, yP - 3.6)], color=TEAL); line([(97, 18), (104, 18)], color=TEAL)
line([(21, 4), (21, yI - 3.6)], color=TEAL); dot(21, 4)
line([(24.5, 4), (24.5, yD), (29, yD)], color=TEAL); dot(24.5, 4)
arrow(21, yP - 4.0, 21, yP - 3.55, color=TEAL, ms=7); arrow(21, yI - 4.0, 21, yI - 3.55, color=TEAL, ms=7)
ax.text(26.6, yD + 1.7, "−y", ha="center", va="center", fontsize=7.4, color=TEAL)
ax.text(60, 2.0, "$y = N$  (sampled every 10 ms)", ha="center", va="center", fontsize=7.4, color=TEAL)
# ---- summing node of the three branches
sumnode(46, yI, [(-1.9, 2.4, "+"), (-1.9, -2.4, "+"), (1.3, 2.4, "+")])
line([(39, yP), (46, yP), (46, yI + 2.4)]); arrow(46, yI + 3.5, 46, yI + 1.65)
arrow(39, yI, 44.4, yI)
line([(39, yD), (46, yD), (46, yI - 2.4)]); arrow(46, yI - 3.5, 46, yI - 1.65)
# ---- gain schedule multiplier
arrow(47.6, yI, 51, yI)
ax.add_patch(Circle((52.6, yI), 1.6, fc="white", ec=NAVY, lw=1.0, zorder=3)); ax.text(52.6, yI, "×", ha="center", va="center", fontsize=9, color=NAVY, zorder=4)
box(47.6, 39, 10, 5.2, ["$1/g(\\lambda_{cmd})$"], ec=ORANGE, fs=7.6)
arrow(52.6, 39, 52.6, yI + 1.65, color=ORANGE)
note(57.6, 46.2, "λ gain schedule (ECU)", fs=6.2, color=ORANGE, ha="right")
# ---- trim + feedforward (box above the summing node, fed from the top)
sumnode(58.5, yI, [(-1.9, 2.4, "+"), (2.3, 1.9, "+")])
arrow(54.2, yI, 56.9, yI)
box(61.0, 38.5, 15.0, 6.6, ["$u_{eq}$ nominal trim", "+ $u_{ff}$ (optional)"], ec=GREY, fs=6.2)
line([(68.5, 38.5), (68.5, 35.6), (58.5, 35.6)], color=GREY); arrow(58.5, 35.6, 58.5, yI + 1.65, color=GREY)
# ---- ZOH, rate limit / saturation
arrow(60.1, yI, 65, yI); ax.text(62.5, yI - 2.4, "$u_k$", ha="center", va="center", fontsize=8, color=NAVY)
box(65, yI - 3.8, 9, 7.6, ["ZOH", "10 ms"], fs=7.6)
arrow(74, yI, 76.5, yI)
box(76.5, yI - 5.8, 12.5, 11.6, ["rate limit", "10 rad/s", "saturation", "0.05–1.4 rad"], fs=6.4)
# anti-windup return: realised throttle -> integrator (conditional integration)
line([(82.75, yI - 5.8), (82.75, 21.5), (38.5, 21.5)], color=GREY, lw=0.7); arrow(38.5, 21.5, 38.5, yI - 2.8, color=GREY, lw=0.7, ms=7)
note(62, 19.6, "realised throttle → conditional anti-windup", fs=5.8)
note(62, 17.8, "(integrator frozen if the command is not realised)", fs=5.8)
# ---- plant
arrow(89, yI, 91, yI)
box(91, 37, 11, 8.5, ["throttle", "servo", "$\\tau_a$"], fs=7.0)
line([(91, yI), (96.5, yI)]); arrow(96.5, yI, 96.5, 37)
box(91, 47.5, 11, 8.5, ["H$_2$-ICE model", "MVEM (1)–(5)", "delay, CCV, $T_L$"], ec=TEAL, lw=1.2, fs=6.6)
arrow(96.5, 45.5, 96.5, 47.5)
arrow(96.5, 59.8, 96.5, 56.0, color=GREY, ms=7); ax.text(97.8, 58.6, "$T_L$ (load)", ha="left", va="center", fontsize=7.4, color=GREY)
line([(102, 51.75), (104, 51.75), (104, 18), (97, 18)], color=TEAL)
ax.text(103.2, 35, "$N$", ha="center", va="center", fontsize=9, color=TEAL, bbox=dict(fc="white", ec="none", pad=1))

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(S, "figures", f"F0b_block_diagram.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight", facecolor="white")
print("block diagram written")
