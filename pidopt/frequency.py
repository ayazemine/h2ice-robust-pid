"""Numerical linearisation at the operating point and loop robustness
indicators (GM, PM, Ms, Mt, crossover) for PID/FOPID loops. Internal delays are
handled exactly: G(jw) = C (jwI - A - Bs Cs e^{-jw tau})^{-1} Bu."""
from __future__ import annotations

import numpy as np

from .backend import Backend
from .controllers import controller_freq

_NP = Backend("numpy")


def linearise(plant, scen, k=0):
    p = {n: v[k:k + 1] for n, v in scen.params.items()}
    w = {n: np.broadcast_to(v[0], (scen.K,))[k:k + 1].copy() for n, v in scen.w.items()}
    x0 = scen.x_eq[k].astype(float)
    u0 = float(scen.u_eq[k])
    n = len(x0)
    sc = np.array(plant.x_scale, float)
    sd0 = None
    if plant.has_delay:
        sd0 = float(plant.delay_signal(_NP, [np.array([v]) for v in x0], p, w)[0])

    def f(x, u, sd):
        ww = dict(w)
        if plant.has_delay:
            ww["sd"] = np.array([sd])
        dx = plant.deriv(_NP, [np.array([v]) for v in x], np.array([u]), p, ww)
        return np.array([float(np.asarray(d).reshape(-1)[0]) for d in dx])

    def y(x, sd):
        ww = dict(w)
        if plant.has_delay:
            ww["sd"] = np.array([sd])
        return float(np.asarray(plant.output(_NP, [np.array([v]) for v in x], p, ww)).reshape(-1)[0])

    A = np.zeros((n, n)); C = np.zeros(n)
    for j in range(n):
        h = 1e-6 * sc[j]
        xp = x0.copy(); xp[j] += h
        xm = x0.copy(); xm[j] -= h
        A[:, j] = (f(xp, u0, sd0) - f(xm, u0, sd0)) / (2 * h)
        C[j] = (y(xp, sd0) - y(xm, sd0)) / (2 * h)
    hu = 1e-6 * plant.u_scale
    Bu = (f(x0, u0 + hu, sd0) - f(x0, u0 - hu, sd0)) / (2 * hu)
    Bs = np.zeros(n); Cs = np.zeros(n); tau = 0.0
    if plant.has_delay:
        hs = 1e-6 * max(abs(sd0), 1.0)
        Bs = (f(x0, u0, sd0 + hs) - f(x0, u0, sd0 - hs)) / (2 * hs)
        for j in range(n):
            h = 1e-6 * sc[j]
            xp = x0.copy(); xp[j] += h
            xm = x0.copy(); xm[j] -= h
            Cs[j] = (float(plant.delay_signal(_NP, [np.array([v]) for v in xp], p, w)[0]) -
                     float(plant.delay_signal(_NP, [np.array([v]) for v in xm], p, w)[0])) / (2 * h)
        tau = float(plant.delay_time(_NP, [np.array([v]) for v in x0], p, w)[0])
    gk = plant.gain_schedule_eq(x0, u0, p)
    return {"A": A, "Bu": Bu, "C": C, "Bs": Bs, "Cs": Cs, "tau": tau, "gk": float(gk)}


def plant_freq(lin, w):
    A, Bu, C, Bs, Cs, tau = lin["A"], lin["Bu"], lin["C"], lin["Bs"], lin["Cs"], lin["tau"]
    n = A.shape[0]
    G = np.empty(len(w), complex)
    I = np.eye(n)
    BsCs = np.outer(Bs, Cs)
    for i, wi in enumerate(w):
        M = 1j * wi * I - A - BsCs * np.exp(-1j * wi * tau)
        G[i] = C @ np.linalg.solve(M, Bu)
    return G


def freq_grid(plant):
    return np.logspace(-5, np.log10(np.pi / plant.dt), 4000)


def loop_margins(plant, lin, kind, theta, Tf, w=None, oust=None, dt_c=None, G=None):
    """Margins of L = a gk C G. FOPID uses the IMPLEMENTED Oustaloup filters when
    ``oust`` is given (consistent with the closed-loop poles of
    ``stability_report``); ``G`` may be pre-computed on ``w``."""
    if w is None:
        w = freq_grid(plant)
    if G is None:
        G = plant_freq(lin, w)
    Cj = controller_freq(kind, theta, w, Tf, oust=oust, dt=dt_c or plant.dt)
    L = plant.action * lin["gk"] * Cj * G
    S = 1.0 / (1.0 + L)
    T = L * S
    mag = np.abs(L)
    ph = np.unwrap(np.angle(L))
    res = {"w": w, "L": L, "S": S, "T": T, "Ms": float(np.max(np.abs(S))), "Mt": float(np.max(np.abs(T)))}
    # gain crossover(s)
    idx = np.where((mag[:-1] - 1) * (mag[1:] - 1) < 0)[0]
    if len(idx):
        pms = [180.0 + np.degrees(ph[i]) for i in idx]
        pms = [((pm + 180) % 360) - 180 for pm in pms]
        j = int(np.argmin(pms))
        res["PM"] = float(pms[j]); res["wc"] = float(w[idx[j]])
    else:
        res["PM"] = np.inf; res["wc"] = np.nan
    # phase crossover(s): Im L changes sign with Re L < 0
    im = L.imag
    idx = np.where((im[:-1] * im[1:] < 0) & (L.real[:-1] < 0))[0]
    if len(idx):
        gms = [-20 * np.log10(np.abs(L[i])) for i in idx]
        j = int(np.argmin(gms))
        res["GM_dB"] = float(gms[j]); res["w180"] = float(w[idx[j]])
    else:
        res["GM_dB"] = np.inf; res["w180"] = np.nan
    return res


def _pade_ss(tau, order=3):
    """State-space Pade approximation of exp(-s tau)."""
    from math import factorial

    from scipy.signal import tf2ss
    if tau <= 0:
        return np.zeros((0, 0)), np.zeros((0, 1)), np.zeros((1, 0)), np.ones((1, 1))
    n = order
    c = [factorial(2 * n - k) * factorial(n) / (factorial(2 * n) * factorial(k) * factorial(n - k)) for k in range(n + 1)]
    num = [c[k] * (-tau) ** k for k in range(n + 1)][::-1]
    den = [c[k] * tau ** k for k in range(n + 1)][::-1]
    return tf2ss(num, den)


def closed_loop_matrix(plant, lin, kind, theta, Tf, oust, pade=3, dt_c=None):
    """Linear closed-loop state matrix (plant + Pade delay + PID/PID2F/FOPID
    with the Oustaloup approximation actually implemented). Stability <=>
    all eigenvalues in the open left half-plane."""
    from .controllers import oust_band, oustaloup_residues
    A, Bu, C, Bs, Cs = lin["A"], lin["Bu"], lin["C"], lin["Bs"], lin["Cs"]
    n = A.shape[0]
    Ad, Bd, Cd, Dd = _pade_ss(lin["tau"], pade) if np.any(Bs) else _pade_ss(0.0)
    nd = Ad.shape[0]
    Kp, Ki, Kd = theta[0], theta[1], theta[2]
    Tfe = theta[3] if kind == "PID2F" else Tf
    frac = kind == "FOPID"
    if frac:
        wb, wh, N = oust_band(oust, dt_c or plant.dt)
        pi, Ri, Kfi = [v[0] for v in oustaloup_residues(np.array([1.0 - theta[3]]), wb, wh, N)]
        pd, Rd, Kfd = [v[0] for v in oustaloup_residues(np.array([theta[4] - 1.0]), wb, wh, N)]
        M = len(pi)
    else:
        M = 0
    g = plant.action * lin["gk"]
    sizes = [n, nd, M, 1, M, 1]
    off = np.cumsum([0] + sizes)
    ntot = off[-1]

    def f(s):
        x, xd = s[off[0]:off[1]], s[off[1]:off[2]]
        oi, xi = s[off[2]:off[3]], s[off[3]]
        od, z = s[off[4]:off[5]], s[off[5]]
        y = C @ x
        e = -y
        s_in = Cs @ x
        dxd = (Ad @ xd + Bd[:, 0] * s_in) if nd else np.zeros(0)
        s_out = (Cd[0] @ xd + Dd[0, 0] * s_in) if nd else s_in
        if frac:
            e_i = Kfi * (e + Ri @ oi)
            doi = -pi * oi + e
            v_d = Kfd * (-y + Rd @ od)
            dod = -pd * od - y
        else:
            e_i, v_d = e, -y
            doi = dod = np.zeros(0)
        D = (Kd / Tfe) * (v_d - z)
        dz = (v_d - z) / Tfe
        u = g * (Kp * e + Ki * xi + D)
        dx = A @ x + Bu * u + Bs * s_out
        return np.concatenate([dx, dxd, doi, [e_i], dod, [dz]])

    Acl = np.empty((ntot, ntot))
    I = np.eye(ntot)
    for j in range(ntot):
        Acl[:, j] = f(I[j])
    return Acl


def stability_report(plant, lin, kind, theta, Tf, oust, dt_c=None):
    ol = np.linalg.eigvals(lin["A"])
    try:
        cl = np.linalg.eigvals(closed_loop_matrix(plant, lin, kind, np.asarray(theta, float), Tf, oust, dt_c=dt_c))
        cl_max = float(np.max(cl.real))
    except Exception:  # noqa: BLE001
        cl_max = np.nan
    return {"OL unstable poles": int(np.sum(ol.real > 1e-9)), "max Re(CL pole)": cl_max,
            "CL stable": bool(cl_max < -1e-9) if np.isfinite(cl_max) else False}


def ms_constrained_pid(plant, lin, lb, ub, Tf, Ms_max=1.4, seed=0, maxiter=60):
    """MIGO-type industrial baseline (Astrom & Hagglund 2006, 'M-constrained
    integral gain optimisation'): maximise the integral gain Ki subject to
    closed-loop stability and Ms <= Ms_max on the linearised loop (delay exact in
    the frequency response, Pade(3) for the pole check). Returns [Kp, Ki, Kd]
    or None. Model-based but uses only the input-output model at the operating
    point, as a loop-shaping engineer would."""
    from scipy.optimize import differential_evolution
    w = freq_grid(plant)
    G = plant_freq(lin, w)
    g = plant.action * lin["gk"]
    lb = np.asarray(lb[:3], float)
    ub = np.asarray(ub[:3], float)

    def ms_of(th):
        L = g * controller_freq("PID", th, w, Tf) * G
        return float(np.max(np.abs(1.0 / (1.0 + L))))

    def cost(z):
        th = lb + z * (ub - lb)
        Ms = ms_of(th)
        pen = 10.0 * max(Ms - Ms_max, 0.0)
        if pen == 0.0:
            try:
                ev = np.linalg.eigvals(closed_loop_matrix(plant, lin, "PID", th, Tf, None))
                if np.max(ev.real) >= -1e-9:
                    pen = 10.0 + float(np.max(ev.real))
            except Exception:  # noqa: BLE001
                pen = 100.0
        return -th[1] / max(ub[1], 1e-30) + pen

    res = differential_evolution(cost, [(0.0, 1.0)] * 3, seed=seed, maxiter=maxiter, tol=1e-8, polish=True)
    th = lb + res.x * (ub - lb)
    if cost(res.x) > 0:   # constraint not met
        return None
    return th.tolist()
