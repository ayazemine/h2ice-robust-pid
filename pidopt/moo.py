"""NSGA-II (Deb et al., 2002) for the bi-objective tuning problem, plus
2-D hypervolume and knee-point selection."""
from __future__ import annotations

import numpy as np


def nondominated_sort(F):
    n = len(F)
    S = [[] for _ in range(n)]
    cnt = np.zeros(n, int)
    rank = np.zeros(n, int)
    fronts = [[]]
    for p in range(n):
        dom = np.all(F[p] <= F, axis=1) & np.any(F[p] < F, axis=1)
        S[p] = list(np.where(dom)[0])
        cnt[p] = np.sum(np.all(F <= F[p], axis=1) & np.any(F < F[p], axis=1))
        if cnt[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    rank[q] = i + 1
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return rank, fronts[:-1]


def crowding(F):
    n, m = F.shape
    d = np.zeros(n)
    for j in range(m):
        o = np.argsort(F[:, j])
        d[o[0]] = d[o[-1]] = np.inf
        rngj = F[o[-1], j] - F[o[0], j]
        if rngj <= 0:
            continue
        d[o[1:-1]] += (F[o[2:], j] - F[o[:-2], j]) / rngj
    return d


def sbx(rng, P1, P2, lb, ub, eta=20, pc=0.9):
    u = rng.random(P1.shape)
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    do = rng.random(len(P1))[:, None] < pc
    C1 = np.where(do, 0.5 * ((1 + beta) * P1 + (1 - beta) * P2), P1)
    C2 = np.where(do, 0.5 * ((1 - beta) * P1 + (1 + beta) * P2), P2)
    return np.clip(C1, lb, ub), np.clip(C2, lb, ub)


def poly_mut(rng, X, lb, ub, eta=20, pm=None):
    n, d = X.shape
    pm = pm or 1.0 / d
    u = rng.random((n, d))
    delta = np.where(u < 0.5, (2 * u) ** (1 / (eta + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (eta + 1)))
    m = rng.random((n, d)) < pm
    return np.clip(X + m * delta * (ub - lb), lb, ub)


def nsga2(fobj2, lb, ub, pop, max_fes, seed, archive_size=None):
    """NSGA-II. Like ``moead`` it keeps an external non-dominated archive of ALL
    evaluated points (same size cap), so the two algorithms are compared on the
    same kind of output (final-population-only output would bias HV/IGD+)."""
    rng = np.random.default_rng(seed)
    pop = pop + (pop % 2)
    d = len(lb)
    X = lb + rng.random((pop, d)) * (ub - lb)
    F = fobj2(X)
    fes = pop
    hist = []
    asz = archive_size or 2 * pop
    AX, AF = update_archive(np.empty((0, d)), np.empty((0, F.shape[1])), X, F, asz)
    while fes + pop <= max_fes:
        rank, _ = nondominated_sort(F)
        cd = crowding_by_front(F, rank)
        def tour():
            a, b = rng.integers(0, pop, 2)
            if rank[a] < rank[b] or (rank[a] == rank[b] and cd[a] > cd[b]):
                return a
            return b
        par = np.array([tour() for _ in range(pop)])
        C1, C2 = sbx(rng, X[par[0::2]], X[par[1::2]], lb, ub)
        Q = poly_mut(rng, np.vstack([C1, C2]), lb, ub)
        FQ = fobj2(Q)
        fes += len(Q)
        AX, AF = update_archive(AX, AF, Q, FQ, asz)
        R, FR = np.vstack([X, Q]), np.vstack([F, FQ])
        rank, fronts = nondominated_sort(FR)
        sel = []
        for fr in fronts:
            if len(sel) + len(fr) <= pop:
                sel += fr
            else:
                c = crowding(FR[fr])
                sel += list(np.array(fr)[np.argsort(-c)[:pop - len(sel)]])
                break
        X, F = R[sel], FR[sel]
        hist.append(F.copy())
    return {"X": AX, "F": AF, "front": np.ones(len(AF), bool), "fes": fes, "history": hist}


def update_archive(AX, AF, X, F, max_size):
    """External non-dominated archive (duplicates removed, crowding truncation)."""
    X = np.vstack([AX, X]) if len(AX) else X
    F = np.vstack([AF, F]) if len(AF) else F
    _, uniq = np.unique(np.round(F, 12), axis=0, return_index=True)
    X, F = X[uniq], F[uniq]
    rank, _ = nondominated_sort(F)
    X, F = X[rank == 0], F[rank == 0]
    while len(F) > max_size:
        c = crowding(F)
        j = int(np.argmin(c))
        X, F = np.delete(X, j, 0), np.delete(F, j, 0)
    return X, F


def moead(fobj2, lb, ub, pop, max_fes, seed, T_nb=None, delta=0.9, nr=2, archive_size=None):
    """MOEA/D with Tchebycheff decomposition and DE operator (Li & Zhang, 2009),
    batched: one offspring per subproblem per generation. An external
    non-dominated archive of ALL evaluated solutions is kept and returned (the
    subproblem population alone under-represents the front)."""
    rng = np.random.default_rng(seed)
    d = len(lb)
    Wt = np.column_stack([np.linspace(0, 1, pop), 1 - np.linspace(0, 1, pop)])
    Wt = np.maximum(Wt, 1e-6)
    T_nb = T_nb or max(3, pop // 10)
    dist = np.linalg.norm(Wt[:, None] - Wt[None], axis=2)
    B = np.argsort(dist, axis=1)[:, :T_nb]
    X = lb + rng.random((pop, d)) * (ub - lb)
    F = fobj2(X)
    fes = pop
    z = F.min(axis=0)
    asz = archive_size or 2 * pop
    AX, AF = update_archive(np.empty((0, d)), np.empty((0, F.shape[1])), X, F, asz)
    while fes + pop <= max_fes:
        use_nb = rng.random(pop) < delta
        Y = np.empty_like(X)
        for i in range(pop):
            P = B[i] if use_nb[i] else np.arange(pop)
            r1, r2 = rng.choice(P, 2, replace=False)
            v = X[i] + 0.5 * (X[r1] - X[r2])
            mask = rng.random(d) < 1.0
            v = np.where(mask, v, X[i])
            Y[i] = v
        Y = poly_mut(rng, np.clip(Y, lb, ub), lb, ub)
        FY = fobj2(Y)
        fes += pop
        AX, AF = update_archive(AX, AF, Y, FY, asz)
        z = np.minimum(z, FY.min(axis=0))
        for i in range(pop):
            P = B[i] if use_nb[i] else np.arange(pop)
            P = rng.permutation(P)
            g_new = np.max(Wt[P] * np.abs(FY[i] - z), axis=1)
            g_old = np.max(Wt[P] * np.abs(F[P] - z), axis=1)
            rep = P[g_new < g_old][:nr]
            X[rep], F[rep] = Y[i], FY[i]
    return {"X": AX, "F": AF, "front": np.ones(len(AF), bool), "fes": fes}


def crowding_by_front(F, rank):
    cd = np.zeros(len(F))
    for r in np.unique(rank):
        idx = np.where(rank == r)[0]
        cd[idx] = crowding(F[idx])
    return cd


def hypervolume_2d(F, ref):
    F = F[np.all(F < ref, axis=1)]
    if len(F) == 0:
        return 0.0
    F = F[np.argsort(F[:, 0])]
    hv, best2 = 0.0, ref[1]
    for f1, f2 in F:
        if f2 < best2:
            hv += (ref[0] - f1) * (best2 - f2)
            best2 = f2
    return float(hv)


def knee_point(F):
    """Point of the (normalised) front with maximum distance to the line
    joining its extreme points."""
    if len(F) < 3:
        return int(np.argmin(F.sum(axis=1)))
    Fn = (F - F.min(0)) / np.maximum(F.max(0) - F.min(0), 1e-12)
    a, b = Fn[np.argmin(Fn[:, 0])], Fn[np.argmin(Fn[:, 1])]
    ab = b - a
    nrm = np.linalg.norm(ab)
    if nrm < 1e-12:
        return int(np.argmin(Fn.sum(axis=1)))
    dist = np.abs(ab[0] * (a[1] - Fn[:, 1]) - ab[1] * (a[0] - Fn[:, 0])) / nrm
    return int(np.argmax(dist))


def igd_plus(F, Z):
    """IGD+ (Ishibuchi et al., 2015) of approximation F w.r.t. reference front Z
    (minimisation; weakly Pareto-compliant)."""
    F, Z = np.atleast_2d(F), np.atleast_2d(Z)
    if len(F) == 0 or len(Z) == 0:
        return np.nan
    d = np.sqrt(np.sum(np.maximum(F[None, :, :] - Z[:, None, :], 0.0) ** 2, axis=2))
    return float(np.mean(np.min(d, axis=1)))
