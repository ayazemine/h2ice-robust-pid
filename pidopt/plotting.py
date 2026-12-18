"""Publication-quality figures (vector PDF + 600 dpi PNG)."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = ["#4C72B0", "#55A868", "#8172B2", "#CCB974", "#64B5CD", "#8C8C8C", "#DD8452",
           "#937860", "#DA8BC3", "#2F4B7C", "#A05195", "#665191"]
PROPOSED_COLOR = "#C44E52"
HIGHLIGHT = "Proposed"   # reference optimiser whose controllers are emphasised (set by analysis/report)


def is_ref(label):
    h = HIGHLIGHT
    return label == h or label.startswith(h + "-") or label.startswith(h + "+")


def setup_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": ":", "lines.linewidth": 1.2,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def color_map(labels):
    cm, i = {}, 0
    for lb in labels:
        if is_ref(lb):
            cm[lb] = PROPOSED_COLOR
        else:
            cm[lb] = PALETTE[i % len(PALETTE)]
            i += 1
    return cm


def save(fig, path_noext):
    os.makedirs(os.path.dirname(path_noext), exist_ok=True)
    fig.savefig(path_noext + ".pdf")
    fig.savefig(path_noext + ".png", dpi=600)
    plt.close(fig)


def convergence(curves_by_alg, grid, path, title="", logy=True):
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    cm = color_map(list(curves_by_alg))
    for name, C in curves_by_alg.items():
        med = np.nanmedian(C, axis=0)
        q1, q3 = np.nanpercentile(C, 25, axis=0), np.nanpercentile(C, 75, axis=0)
        lw = 1.8 if is_ref(name) else 1.0
        ax.plot(grid, med, color=cm[name], lw=lw, label=name)
        ax.fill_between(grid, q1, q3, color=cm[name], alpha=0.15, lw=0)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("Function evaluations")
    ax.set_ylabel("Best cost (median, IQR)")
    if title:
        ax.set_title(title)
    ax.legend(ncol=2, frameon=False)
    save(fig, path)


def boxplot(data_by_alg, path, ylabel="Final cost", title="", logy=False):
    names = list(data_by_alg)
    fig, ax = plt.subplots(figsize=(max(3.5, 0.45 * len(names) + 1), 2.6))
    cm = color_map(names)
    bp = ax.boxplot([data_by_alg[n] for n in names], patch_artist=True, widths=0.6,
                    medianprops={"color": "k"}, flierprops={"markersize": 2})
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(cm[n]); patch.set_alpha(0.6)
    rng = np.random.default_rng(0)
    for i, n in enumerate(names):
        v = np.asarray(data_by_alg[n])
        ax.scatter(i + 1 + rng.uniform(-0.15, 0.15, len(v)), v, s=3, color="k", alpha=0.5, zorder=3)
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    if title:
        ax.set_title(title)
    save(fig, path)


def responses(traces_by_label, path, y_label, u_label, extra_vars=(), title="", t_unit="s"):
    """traces_by_label: label -> dict(t, r, y, u, extras...)"""
    nrow = 2 + len(extra_vars)
    fig, axs = plt.subplots(nrow, 1, figsize=(7.0, 1.6 * nrow + 0.4), sharex=True)
    cm = color_map(list(traces_by_label))
    first = next(iter(traces_by_label.values()))
    axs[0].plot(first["t"], first["r"], "k--", lw=1.0, label="Reference")
    for lb, tr in traces_by_label.items():
        lw = 1.6 if is_ref(lb) else 1.0
        axs[0].plot(tr["t"], tr["y"], color=cm[lb], lw=lw, label=lb)
        axs[1].plot(tr["t"], tr["u"], color=cm[lb], lw=lw)
        for j, (nm, lab) in enumerate(extra_vars):
            if nm in tr:
                axs[2 + j].plot(tr["t"], tr[nm], color=cm[lb], lw=lw)
    axs[0].set_ylabel(y_label)
    axs[1].set_ylabel(u_label)
    for j, (nm, lab) in enumerate(extra_vars):
        axs[2 + j].set_ylabel(lab)
    axs[-1].set_xlabel(f"Time ({t_unit})")
    axs[0].legend(ncol=4, frameon=False, loc="best")
    if title:
        axs[0].set_title(title)
    fig.align_ylabels(axs)
    save(fig, path)


def violin(data_by_label, path, ylabel, logy=True, title=""):
    names = list(data_by_label)
    fig, ax = plt.subplots(figsize=(max(3.5, 0.55 * len(names) + 1), 2.8))
    cm = color_map(names)
    vals = [np.asarray(data_by_label[n], float) for n in names]
    vals_plot = [np.log10(np.maximum(v, 1e-12)) if logy else v for v in vals]
    parts = ax.violinplot(vals_plot, showmedians=True, showextrema=False, widths=0.8)
    for b, n in zip(parts["bodies"], names):
        b.set_facecolor(cm[n]); b.set_alpha(0.6)
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_ylabel(("log$_{10}$ " if logy else "") + ylabel)
    if title:
        ax.set_title(title)
    save(fig, path)


def bode_nyquist(margins_by_label, path):
    fig = plt.figure(figsize=(7.0, 2.8))
    a1 = fig.add_subplot(2, 2, 1)
    a2 = fig.add_subplot(2, 2, 3, sharex=a1)
    a3 = fig.add_subplot(1, 2, 2)
    cm = color_map(list(margins_by_label))
    Ms_max = 0
    for lb, m in margins_by_label.items():
        w, L = m["w"], m["L"]
        a1.semilogx(w, 20 * np.log10(np.abs(L)), color=cm[lb], label=lb)
        a2.semilogx(w, np.degrees(np.unwrap(np.angle(L))), color=cm[lb])
        a3.plot(L.real, L.imag, color=cm[lb])
        a3.plot(L.real, -L.imag, color=cm[lb], ls=":", lw=0.6)
        Ms_max = max(Ms_max, m["Ms"])
    th = np.linspace(0, 2 * np.pi, 400)
    for Ms, ls in ((1.4, "--"), (2.0, "-.")):
        a3.plot(-1 + np.cos(th) / Ms, np.sin(th) / Ms, "k", ls=ls, lw=0.7, label=f"$M_s$={Ms}")
    a3.plot([-1], [0], "k+", ms=8)
    a3.set_xlim(-3, 1); a3.set_ylim(-2.5, 1.5)
    a3.set_xlabel("Re $L(j\\omega)$"); a3.set_ylabel("Im $L(j\\omega)$")
    a3.legend(frameon=False, fontsize=6.5)
    a1.axhline(0, color="k", lw=0.6)
    a2.axhline(-180, color="k", lw=0.6)
    a1.set_ylabel("|L| (dB)"); a2.set_ylabel(r"$\angle L$ (deg)"); a2.set_xlabel("ω (rad/s)")
    a1.legend(frameon=False, fontsize=6, ncol=2)
    save(fig, path)


def pareto(front_F, path, labels=("ITAE (norm.)", "TV (norm.)"), points=None, knee=None, all_F=None):
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    if all_F is not None:
        ax.scatter(all_F[:, 0], all_F[:, 1], s=3, color="0.75", label="Final populations")
    o = np.argsort(front_F[:, 0])
    ax.plot(front_F[o, 0], front_F[o, 1], "-o", ms=2.5, color=PROPOSED_COLOR, lw=1.0, label="Pooled Pareto front (NSGA-II + MOEA/D)")
    if knee is not None:
        ax.scatter([knee[0]], [knee[1]], marker="*", s=90, color="k", zorder=5, label="Knee")
    if points:
        cm = color_map(list(points))
        for lb, (a, b) in points.items():
            ax.scatter([a], [b], marker="s", s=18, color=cm[lb], label=lb, zorder=4)
    ax.set_xlabel(labels[0]); ax.set_ylabel(labels[1])
    ax.legend(frameon=False, fontsize=6.5)
    save(fig, path)


def sweep(x, curves_by_label, path, xlabel, ylabel, logy=True, nominal=None):
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    cm = color_map(list(curves_by_label))
    for lb, y in curves_by_label.items():
        ax.plot(x, y, "-o", ms=2.5, color=cm[lb], lw=1.6 if is_ref(lb) else 1.0, label=lb)
    if nominal is not None:
        ax.axvline(nominal, color="k", ls=":", lw=0.8)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=6.5)
    save(fig, path)


def sweep_band(x, med_by_label, lo_by_label, hi_by_label, path, xlabel, ylabel, logy=True, nominal=None):
    """Sweep with a median line and an inter-quartile band per controller (several
    disturbance realisations per sweep point)."""
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    cm = color_map(list(med_by_label))
    for lb, y in med_by_label.items():
        y = np.asarray(y, float)
        ax.plot(x, y, "-o", ms=2.5, color=cm[lb], lw=1.6 if is_ref(lb) else 1.0, label=lb)
        lo, hi = np.asarray(lo_by_label[lb], float), np.asarray(hi_by_label[lb], float)
        ax.fill_between(x, lo, hi, color=cm[lb], alpha=0.15, lw=0)
    if nominal is not None:
        ax.axvline(nominal, color="k", ls=":", lw=0.8)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=6.5)
    save(fig, path)


def grouped_bars(values, groups, series, path, ylabel, logy=False):
    """values[group][series] -> grouped bar chart (e.g. Morris mu* per parameter per controller)."""
    ng, ns = len(groups), len(series)
    fig, ax = plt.subplots(figsize=(max(3.5, 0.55 * ng + 1.2), 2.6))
    cm = color_map(list(series))
    wdt = 0.8 / max(ns, 1)
    for j, s in enumerate(series):
        xs = np.arange(ng) + (j - (ns - 1) / 2) * wdt
        ax.bar(xs, [values[g].get(s, np.nan) for g in groups], width=wdt, color=cm[s], alpha=0.85, label=s)
    ax.set_xticks(np.arange(ng))
    ax.set_xticklabels(groups, rotation=35, ha="right")
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=6.5, ncol=2)
    save(fig, path)


def bars(values_by_label, path, ylabel, logy=False):
    names = list(values_by_label)
    fig, ax = plt.subplots(figsize=(max(3.5, 0.45 * len(names) + 1), 2.4))
    cm = color_map(names)
    ax.bar(range(len(names)), [values_by_label[n] for n in names], color=[cm[n] for n in names], alpha=0.8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    save(fig, path)


def cd_diagram(names, ranks, CD, path, title=""):
    """Demsar-style critical-difference diagram."""
    o = np.argsort(ranks)
    names = [names[i] for i in o]
    ranks = np.asarray(ranks)[o]
    k = len(names)
    fig, ax = plt.subplots(figsize=(7.0, 0.35 * k / 2 + 1.4))
    ax.set_xlim(0.5, k + 0.5); ax.set_ylim(0, 1)
    ax.axis("off")
    ax.hlines(0.85, 1, k, color="k", lw=1)
    for i in range(1, k + 1):
        ax.vlines(i, 0.83, 0.87, color="k", lw=1)
        ax.text(i, 0.9, str(i), ha="center", fontsize=8)
    half = (k + 1) // 2
    for j, (n, r) in enumerate(zip(names, ranks)):
        if j < half:
            y = 0.75 - 0.08 * j; xt = 0.6; ha = "left"
        else:
            y = 0.75 - 0.08 * (k - 1 - j); xt = k + 0.4; ha = "right"
        ax.plot([r, r, xt], [0.85, y, y], color=PROPOSED_COLOR if is_ref(n) else "k", lw=0.8)
        ax.text(xt, y + 0.015, f"{n} ({r:.2f})", ha=ha, fontsize=7.5)
    ax.hlines(0.97, 1, 1 + CD, color="k", lw=2)
    ax.text(1 + CD / 2, 0.99, f"CD = {CD:.2f}", ha="center", fontsize=7.5)
    # cliques (groups not significantly different)
    yb = 0.8
    for i in range(k):
        j = i
        while j + 1 < k and ranks[j + 1] - ranks[i] <= CD:
            j += 1
        if j > i:
            ax.hlines(yb, ranks[i] - 0.03, ranks[j] + 0.03, color="0.3", lw=2.2)
            yb -= 0.025
    if title:
        ax.set_title(title)
    save(fig, path)
