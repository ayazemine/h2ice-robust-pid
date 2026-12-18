"""Statistics for metaheuristic comparisons (Derrac et al., 2011 guidelines)."""
from __future__ import annotations

import numpy as np
from scipy import stats as st


def describe(x):
    x = np.asarray(x, float)
    return {"mean": x.mean(), "std": x.std(ddof=1) if len(x) > 1 else 0.0, "best": x.min(),
            "median": np.median(x), "worst": x.max()}


def a12(x, y):
    """Vargha-Delaney A12: P(X < Y) (+0.5 ties); X better (minimisation) if > 0.5."""
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] < y[None, :]).sum() + 0.5 * (x[:, None] == y[None, :]).sum()
    return gt / (len(x) * len(y))


def holm(pvals):
    p = np.asarray(pvals, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


def compare_to_reference(results: dict, ref: str, alpha=0.05):
    """Mann-Whitney U (two-sided) of ref vs each other algorithm, Holm-corrected."""
    names = [n for n in results if n != ref]
    raw, rows = [], []
    for n in names:
        try:
            p = st.mannwhitneyu(results[ref], results[n], alternative="two-sided").pvalue
        except ValueError:
            p = 1.0
        raw.append(p)
    adj = holm(raw) if raw else []
    for n, p, pa in zip(names, raw, adj):
        A = a12(results[ref], results[n])
        if pa < alpha:
            sign = "+" if np.median(results[ref]) < np.median(results[n]) else "-"
        else:
            sign = "="
        rows.append({"algorithm": n, "p": p, "p_holm": pa, "A12": A, "sign": sign})
    return rows


def friedman(matrix, names, control="Proposed"):
    """matrix: (n_problems, n_algorithms) of mean errors. Returns ranks, stats,
    Iman-Davenport correction and Nemenyi critical difference."""
    M = np.asarray(matrix, float)
    N, k = M.shape
    ranks = np.vstack([st.rankdata(row) for row in M])
    R = ranks.mean(axis=0)
    chi2 = 12 * N / (k * (k + 1)) * (np.sum(R ** 2) - k * (k + 1) ** 2 / 4)
    # tie correction (Conover 1999): chi2 / (1 - sum(t^3 - t) / (N k (k^2 - 1)))
    tie = 0.0
    for row in ranks:
        _, cnt = np.unique(row, return_counts=True)
        tie += float(np.sum(cnt ** 3 - cnt))
    denom = 1.0 - tie / (N * k * (k ** 2 - 1))
    if denom > 0:
        chi2 = chi2 / denom
    p_chi = 1 - st.chi2.cdf(chi2, k - 1)
    FF = (N - 1) * chi2 / (N * (k - 1) - chi2) if N * (k - 1) - chi2 > 0 else np.inf
    p_ff = 1 - st.f.cdf(FF, k - 1, (k - 1) * (N - 1)) if np.isfinite(FF) else 0.0
    q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
           10: 3.164, 11: 3.219, 12: 3.268}
    CD = q05.get(k, 3.3) * np.sqrt(k * (k + 1) / (6 * N))
    out = {"names": list(names), "mean_rank": R, "chi2": chi2, "p": p_chi, "FF": FF, "p_FF": p_ff,
           "CD": CD, "N": N, "k": k}
    # post-hoc vs a control (Demsar 2006): z = (R_i - R_ctrl) / sqrt(k(k+1)/(6N)), Holm-adjusted
    names = list(names)
    if control in names:
        c = names.index(control)
        se = np.sqrt(k * (k + 1) / (6.0 * N))
        z = (R - R[c]) / se
        p_raw = 2 * (1 - st.norm.cdf(np.abs(z)))
        others = [i for i in range(k) if i != c]
        adj = holm(p_raw[others])
        out["posthoc"] = {names[i]: {"z": float(z[i]), "p_holm": float(pa)} for i, pa in zip(others, adj)}
    return out


def kruskal_omnibus(results: dict):
    """Kruskal-Wallis H over independent runs of several algorithms (the correct
    omnibus test for UNPAIRED runs; Friedman over runs would treat runs as blocks)."""
    groups = [np.asarray(v, float) for v in results.values() if len(v) > 0]
    if len(groups) < 2:
        return {"H": np.nan, "p": np.nan, "k": len(groups), "n": int(sum(len(g) for g in groups))}
    try:
        H, p = st.kruskal(*groups)
    except ValueError:
        H, p = np.nan, 1.0
    return {"H": float(H), "p": float(p), "k": len(groups), "n": int(sum(len(g) for g in groups))}


def boot_ci(x, fn=np.median, n_boot=2000, alpha=0.05, seed=0):
    """Percentile bootstrap CI of a statistic of one sample."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    b = np.array([fn(x[i]) for i in idx])
    return (float(np.quantile(b, alpha / 2)), float(np.quantile(b, 1 - alpha / 2)))


def paired_to_reference(results: dict, ref: str, alpha=0.05):
    """Wilcoxon signed-rank of ref vs each other controller on PAIRED samples
    (same random plants / seeds), Holm-corrected, with A12 and the median paired
    difference (other - ref; > 0 means ref better for minimisation)."""
    names = [n for n in results if n != ref]
    x = np.asarray(results[ref], float)
    raw, rows = [], []
    for n in names:
        y = np.asarray(results[n], float)
        ok = np.isfinite(x) & np.isfinite(y)
        d = y[ok] - x[ok]
        try:
            p = st.wilcoxon(d, alternative="two-sided", zero_method="zsplit").pvalue if np.any(d != 0) else 1.0
        except ValueError:
            p = 1.0
        raw.append(p)
    adj = holm(raw) if raw else []
    for n, p, pa in zip(names, raw, adj):
        y = np.asarray(results[n], float)
        ok = np.isfinite(x) & np.isfinite(y)
        d = y[ok] - x[ok]
        A = a12(x[ok], y[ok])
        sign = ("+" if np.median(d) > 0 else "-") if pa < alpha else "="
        rows.append({"algorithm": n, "p": p, "p_holm": pa, "A12": A, "median_diff": float(np.median(d)) if len(d) else np.nan,
                     "sign": sign})
    return rows


def interp_curves(curves, grid):
    """curves: list of (fes, f) -> array (runs, len(grid)) of best-so-far."""
    out = np.empty((len(curves), len(grid)))
    for i, (fe, f) in enumerate(curves):
        fe, f = np.asarray(fe), np.asarray(f)
        idx = np.searchsorted(fe, grid, side="right") - 1
        out[i] = np.where(idx >= 0, f[np.clip(idx, 0, len(f) - 1)], f[0] if len(f) else np.nan)
    return out
