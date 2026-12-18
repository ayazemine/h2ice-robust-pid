"""Population-based optimisers with an identical function-evaluation (FE)
budget and batched evaluation (the whole population is simulated at once).

Competitors: PSO, DE, GWO, WOA, HHO, CMA-ES, L-SHADE.
Proposed   : HL-SHADE-PS = L-SHADE + chaotic opposition-based initialisation
             + stagnation-triggered Levy-flight re-seeding + batch pattern-search
             exploitation in the final budget fraction. Ablation variants switch
             each component off.
"""
from __future__ import annotations

import math

import numpy as np


class Tracker:
    """Wraps the fitness, clips to bounds, enforces the FE budget, and records
    the best-so-far convergence curve."""

    def __init__(self, f, lb, ub, max_fes):
        self.f, self.lb, self.ub, self.max = f, lb, ub, int(max_fes)
        self.fes = 0
        self.best_f = np.inf
        self.best_x = None
        self.curve_fes, self.curve_f = [], []

    @property
    def done(self):
        return self.fes >= self.max

    def __call__(self, X):
        X = np.clip(np.atleast_2d(X), self.lb, self.ub)
        out = np.full(len(X), np.inf)
        n = min(len(X), self.max - self.fes)
        if n <= 0:
            return out
        f = np.asarray(self.f(X[:n]), dtype=float)
        f = np.where(np.isfinite(f), f, 1e12)
        out[:n] = f
        self.fes += n
        i = int(np.argmin(f))
        if f[i] < self.best_f:
            self.best_f, self.best_x = float(f[i]), X[i].copy()
        self.curve_fes.append(self.fes)
        self.curve_f.append(self.best_f)
        return out


def _init(rng, lb, ub, n):
    return lb + rng.random((n, len(lb))) * (ub - lb)


def levy(rng, shape, beta=1.5):
    sig = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
           (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.normal(0, sig, shape)
    v = rng.normal(0, 1, shape)
    return u / np.abs(v) ** (1 / beta)


# ------------------------------------------------------------------ PSO
def pso(tr, lb, ub, pop, rng, w=0.7298, c1=1.49618, c2=1.49618):
    span = ub - lb
    X = _init(rng, lb, ub, pop)
    V = (rng.random(X.shape) - 0.5) * 0.2 * span
    f = tr(X)
    P, pf = X.copy(), f.copy()
    vmax = 0.2 * span
    while not tr.done:
        g = P[np.argmin(pf)]
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = np.clip(w * V + c1 * r1 * (P - X) + c2 * r2 * (g - X), -vmax, vmax)
        X = X + V
        out = (X < lb) | (X > ub)
        X = np.clip(X, lb, ub)
        V[out] = 0.0
        f = tr(X)
        imp = f < pf
        P[imp], pf[imp] = X[imp], f[imp]


# ------------------------------------------------------------------- DE
def de(tr, lb, ub, pop, rng, F=0.5, CR=0.9):
    d = len(lb)
    X = _init(rng, lb, ub, pop)
    f = tr(X)
    while not tr.done:
        idx = np.array([rng.choice(np.delete(np.arange(pop), i), 3, replace=False) for i in range(pop)])
        V = X[idx[:, 0]] + F * (X[idx[:, 1]] - X[idx[:, 2]])
        bad = (V < lb) | (V > ub)
        V = np.where(bad, _init(rng, lb, ub, pop), V)
        mask = rng.random((pop, d)) < CR
        mask[np.arange(pop), rng.integers(0, d, pop)] = True
        U = np.where(mask, V, X)
        fu = tr(U)
        acc = fu <= f
        X[acc], f[acc] = U[acc], fu[acc]


# ------------------------------------------------------------------ GWO
def gwo(tr, lb, ub, pop, rng):
    X = _init(rng, lb, ub, pop)
    f = tr(X)
    LX, Lf = X[np.argsort(f)[:3]].copy(), np.sort(f)[:3].copy()
    while not tr.done:
        a = 2.0 * (1.0 - tr.fes / tr.max)
        Xn = np.zeros_like(X)
        for L in LX:
            A = 2 * a * rng.random(X.shape) - a
            C = 2 * rng.random(X.shape)
            Xn += L - A * np.abs(C * L - X)
        X = np.clip(Xn / 3.0, lb, ub)
        f = tr(X)
        allX = np.vstack([X, LX]); allf = np.concatenate([f, Lf])
        o = np.argsort(allf)[:3]
        LX, Lf = allX[o].copy(), allf[o].copy()


# ------------------------------------------------------------------ WOA
def woa(tr, lb, ub, pop, rng, b=1.0):
    d = len(lb)
    X = _init(rng, lb, ub, pop)
    f = tr(X)
    while not tr.done:
        best = tr.best_x
        a = 2.0 - 2.0 * tr.fes / tr.max
        Xn = X.copy()
        for i in range(pop):
            A = 2 * a * rng.random() - a
            C = 2 * rng.random()
            l = rng.uniform(-1, 1)
            if rng.random() < 0.5:
                if abs(A) < 1:
                    Xn[i] = best - A * np.abs(C * best - X[i])
                else:
                    Xr = X[rng.integers(pop)]
                    Xn[i] = Xr - A * np.abs(C * Xr - X[i])
            else:
                Xn[i] = np.abs(best - X[i]) * np.exp(b * l) * np.cos(2 * np.pi * l) + best
        X = np.clip(Xn, lb, ub)
        f = tr(X)


# ------------------------------------------------------------------ HHO
def hho(tr, lb, ub, pop, rng):
    d = len(lb)
    X = _init(rng, lb, ub, pop)
    f = tr(X)
    while not tr.done:
        rabbit = tr.best_x.copy()
        E1 = 2.0 * (1.0 - tr.fes / tr.max)
        Xn = X.copy()
        dive_Y, dive_Z, dive_i = [], [], []
        plain_i = []
        Xm = X.mean(axis=0)
        for i in range(pop):
            E = E1 * (2 * rng.random() - 1)
            if abs(E) >= 1:
                if rng.random() >= 0.5:
                    Xr = X[rng.integers(pop)]
                    Xn[i] = Xr - rng.random() * np.abs(Xr - 2 * rng.random() * X[i])
                else:
                    Xn[i] = (rabbit - Xm) - rng.random() * (lb + rng.random() * (ub - lb))
                plain_i.append(i)
            else:
                r = rng.random()
                J = 2 * (1 - rng.random())
                if r >= 0.5 and abs(E) >= 0.5:
                    Xn[i] = (rabbit - X[i]) - E * np.abs(J * rabbit - X[i]); plain_i.append(i)
                elif r >= 0.5:
                    Xn[i] = rabbit - E * np.abs(rabbit - X[i]); plain_i.append(i)
                else:
                    ref = X[i] if abs(E) >= 0.5 else Xm
                    Y = rabbit - E * np.abs(J * rabbit - ref)
                    Z = Y + rng.random(d) * levy(rng, d) * 0.01 * (ub - lb)
                    dive_Y.append(Y); dive_Z.append(Z); dive_i.append(i)
        if plain_i:
            pi = np.array(plain_i)
            Xn[pi] = np.clip(Xn[pi], lb, ub)
            fp = tr(Xn[pi])
            X[pi], f[pi] = Xn[pi], fp
        if dive_i and not tr.done:
            di = np.array(dive_i)
            Y = np.clip(np.array(dive_Y), lb, ub)
            fy = tr(Y)
            accY = fy < f[di]
            X[di[accY]], f[di[accY]] = Y[accY], fy[accY]
            rest = ~accY
            if rest.any() and not tr.done:
                Z = np.clip(np.array(dive_Z)[rest], lb, ub)
                fz = tr(Z)
                accZ = fz < f[di[rest]]
                X[di[rest][accZ]], f[di[rest][accZ]] = Z[accZ], fz[accZ]


# --------------------------------------------------------------- CMA-ES
def cmaes(tr, lb, ub, pop, rng, sigma0=0.3):
    d = len(lb)
    span = ub - lb
    lam = 4 + int(3 * np.log(d))
    lam = max(lam, 8)
    mu = lam // 2
    wts = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    wts /= wts.sum()
    mueff = 1.0 / np.sum(wts ** 2)
    cc = (4 + mueff / d) / (d + 4 + 2 * mueff / d)
    cs = (mueff + 2) / (d + mueff + 5)
    c1 = 2 / ((d + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((d + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (d + 1)) - 1) + cs
    chiN = np.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d * d))

    def restart():
        return rng.random(d), sigma0, np.zeros(d), np.zeros(d), np.eye(d), np.eye(d), np.ones(d), 0

    m, sigma, pc, ps, C, Bm, D, gen = restart()
    while not tr.done:
        gen += 1
        Z = rng.standard_normal((lam, d))
        Y = m + sigma * (Z * D) @ Bm.T
        Yc = np.clip(Y, 0, 1)
        f = tr(lb + Yc * span)
        fpen = f + 10.0 * np.sum((Y - Yc) ** 2, axis=1) * (1 + np.abs(f))
        o = np.argsort(fpen)[:mu]
        m_old = m
        m = wts @ Y[o]
        Cinvsqrt = Bm @ np.diag(1 / D) @ Bm.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * Cinvsqrt @ (m - m_old) / sigma
        hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * gen)) / chiN < 1.4 + 2 / (d + 1)
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * (m - m_old) / sigma
        art = (Y[o] - m_old) / sigma
        C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
             + cmu * art.T @ np.diag(wts) @ art)
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
        sigma = min(sigma, 1.0)
        C = np.triu(C) + np.triu(C, 1).T
        Dsq, Bm = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(Dsq, 1e-20))
        if sigma * D.max() < 1e-10 or D.max() / D.min() > 1e7:
            m, sigma, pc, ps, C, Bm, D, gen = restart()


# --------------------------------------------------------- L-SHADE family
def pattern_search(tr, lb, ub, step0=0.05, min_step=1e-6):
    """Batch compass search: all 2d poll points evaluated in one batch."""
    span = ub - lb
    d = len(lb)
    x, fx = tr.best_x.copy(), tr.best_f
    step = step0 * span
    while not tr.done and np.max(step / span) > min_step:
        P = np.vstack([x + np.diag(step), x - np.diag(step)])
        P = np.clip(P, lb, ub)
        fp = tr(P)
        i = int(np.argmin(fp))
        if fp[i] < fx:
            x, fx = P[i].copy(), fp[i]
            step = np.minimum(step * 1.5, 0.25 * span)
        else:
            step = step * 0.5


def _logistic_chaos(rng, n, d, warm=50):
    z = rng.uniform(0.01, 0.99, d)
    for _ in range(warm):
        z = 4 * z * (1 - z)
    out = np.empty((n, d))
    for i in range(n):
        z = 4 * z * (1 - z)
        z = np.where((z < 1e-6) | (np.abs(z - 0.75) < 1e-6) | (z > 1 - 1e-6), rng.uniform(0.01, 0.99, d), z)
        out[i] = z
    return out


def lshade(tr, lb, ub, pop, rng, N_init=None, H=6, p_best=0.11, arc_rate=2.6, N_min=4,
           chaotic_obl=False, levy_restart=False, ps_frac=0.0, stag_gens=8, levy_frac=0.2):
    d = len(lb)
    span = ub - lb
    N_init = N_init or int(round(18 * d))
    budget = int(tr.max * (1.0 - ps_frac))
    if chaotic_obl:
        X = lb + _logistic_chaos(rng, N_init, d) * span
        Xo = lb + ub - X
        allX = np.vstack([X, Xo])
        allf = tr(allX)
        o = np.argsort(allf)[:N_init]
        X, f = allX[o].copy(), allf[o].copy()
    else:
        X = _init(rng, lb, ub, N_init)
        f = tr(X)
    MCR, MF = np.full(H, 0.5), np.full(H, 0.5)
    kmem = 0
    A = np.empty((0, d))
    best_prev, stag = tr.best_f, 0
    fes0 = tr.fes
    while tr.fes < budget:
        N = len(X)
        ri = rng.integers(0, H, N)
        CR = np.where(MCR[ri] < 0, 0.0, np.clip(rng.normal(MCR[ri], 0.1), 0, 1))
        F = MF[ri] + 0.1 * np.tan(np.pi * (rng.random(N) - 0.5))
        while np.any(F <= 0):
            bad = F <= 0
            F[bad] = MF[ri][bad] + 0.1 * np.tan(np.pi * (rng.random(bad.sum()) - 0.5))
        F = np.minimum(F, 1.0)
        pnum = max(2, int(round(p_best * N)))
        order = np.argsort(f)
        pb = order[rng.integers(0, pnum, N)]
        r1 = np.array([rng.choice(np.delete(np.arange(N), i)) for i in range(N)])
        pool = np.vstack([X, A]) if len(A) else X
        r2 = np.empty(N, dtype=int)
        for i in range(N):
            while True:
                c = rng.integers(len(pool))
                if c != i and c != r1[i]:
                    break
            r2[i] = c
        V = X + F[:, None] * (X[pb] - X) + F[:, None] * (X[r1] - pool[r2])
        V = np.where(V < lb, (lb + X) / 2, V)
        V = np.where(V > ub, (ub + X) / 2, V)
        mask = rng.random((N, d)) < CR[:, None]
        mask[np.arange(N), rng.integers(0, d, N)] = True
        U = np.where(mask, V, X)
        fu = tr(U)
        imp = fu < f
        beq = fu <= f
        if imp.any():
            A = np.vstack([A, X[imp]])
            df = f[imp] - fu[imp]
            wk = df / df.sum() if df.sum() > 0 else np.full(df.size, 1.0 / df.size)
            sF, sCR = F[imp], CR[imp]
            MF[kmem] = np.sum(wk * sF ** 2) / max(np.sum(wk * sF), 1e-30)
            MCR[kmem] = -1.0 if (MCR[kmem] < 0 or sCR.max() == 0) else np.sum(wk * sCR ** 2) / max(np.sum(wk * sCR), 1e-30)
            kmem = (kmem + 1) % H
        X[beq], f[beq] = U[beq], fu[beq]
        # linear population size reduction
        frac = (tr.fes - fes0) / max(budget - fes0, 1)
        N_new = int(round(N_init + (N_min - N_init) * frac))
        N_new = max(N_min, N_new)
        if N_new < N:
            keep = np.argsort(f)[:N_new]
            X, f = X[keep], f[keep]
        amax = int(round(arc_rate * len(X)))   # archive size follows the reduced population
        if len(A) > amax:
            A = A[rng.choice(len(A), amax, replace=False)]
        # stagnation-triggered Levy re-seeding (keeps the elite)
        if levy_restart:
            if tr.best_f < best_prev - 1e-12:
                best_prev, stag = tr.best_f, 0
            else:
                stag += 1
            if stag >= stag_gens and tr.fes < budget and len(X) > 2:
                nr = max(1, int(levy_frac * len(X)))
                worst = np.argsort(f)[-nr:]
                Xn = np.clip(tr.best_x + 0.05 * levy(rng, (nr, d)) * span, lb, ub)
                fn = tr(Xn)
                X[worst], f[worst] = Xn, fn
                stag = 0
    if ps_frac > 0 and tr.best_x is not None:
        pattern_search(tr, lb, ub)


def proposed(tr, lb, ub, pop, rng, **kw):
    lshade(tr, lb, ub, pop, rng, chaotic_obl=kw.get("obl", True), levy_restart=kw.get("levy", True),
           ps_frac=0.1 if kw.get("ps", True) else 0.0)


ALGORITHMS = {
    "PSO": pso,
    "DE": de,
    "GWO": gwo,
    "WOA": woa,
    "HHO": hho,
    "CMA-ES": cmaes,
    "L-SHADE": lshade,
    "Proposed": proposed,
    # ablation variants of the proposed method
    "Prop-noOBL": lambda tr, lb, ub, pop, rng: proposed(tr, lb, ub, pop, rng, obl=False),
    "Prop-noLevy": lambda tr, lb, ub, pop, rng: proposed(tr, lb, ub, pop, rng, levy=False),
    "Prop-noPS": lambda tr, lb, ub, pop, rng: proposed(tr, lb, ub, pop, rng, ps=False),
    # single-component variants (2^3 factorial design together with the above, L-SHADE and
    # Proposed) -> main effects AND interactions of the three components (T6b)
    "Prop-onlyOBL": lambda tr, lb, ub, pop, rng: proposed(tr, lb, ub, pop, rng, levy=False, ps=False),
    "Prop-onlyLevy": lambda tr, lb, ub, pop, rng: proposed(tr, lb, ub, pop, rng, obl=False, ps=False),
    # critical control: plain L-SHADE + the SAME final pattern search (= Prop-onlyPS)
    "L-SHADE+PS": lambda tr, lb, ub, pop, rng: proposed(tr, lb, ub, pop, rng, obl=False, levy=False),
}

# factorial coding of the proposed-method variants: (OBL, Levy, PS)
FACTORIAL = {
    "L-SHADE": (0, 0, 0), "Prop-onlyOBL": (1, 0, 0), "Prop-onlyLevy": (0, 1, 0), "L-SHADE+PS": (0, 0, 1),
    "Prop-noPS": (1, 1, 0), "Prop-noLevy": (1, 0, 1), "Prop-noOBL": (0, 1, 1), "Proposed": (1, 1, 1),
}

ALGO_SETTINGS = {
    "PSO": "constriction w=0.7298, c1=c2=1.49618, |v|<=0.2(ub-lb)",
    "DE": "DE/rand/1/bin, F=0.5, CR=0.9",
    "GWO": "a: 2->0 linearly in FEs, elitist leaders",
    "WOA": "a: 2->0 linearly, b=1, p_spiral=0.5",
    "HHO": "E0~U(-1,1), Levy beta=1.5, greedy rapid dives",
    "CMA-ES": "lambda=max(8,4+3ln d), sigma0=0.3 (normalised), restart on stagnation",
    "L-SHADE": "N_init=18d, H=6, p=0.11, |A|=2.6N, LPSR to 4",
    "Proposed": "L-SHADE + chaotic OBL init + Levy re-seeding (stag=8 gen, 20%) + batch pattern search (last 10% FEs)",
    "L-SHADE+PS": "L-SHADE + the same batch pattern search (last 10% FEs); control for the PS component",
}


def run_algorithm(name, fobj, lb, ub, max_fes, pop, seed):
    rng = np.random.default_rng(seed)
    tr = Tracker(fobj, lb, ub, max_fes)
    ALGORITHMS[name](tr, lb, ub, pop, rng)
    return {"x_best": tr.best_x, "f_best": tr.best_f, "curve_fes": np.array(tr.curve_fes),
            "curve_f": np.array(tr.curve_f), "fes": tr.fes}
