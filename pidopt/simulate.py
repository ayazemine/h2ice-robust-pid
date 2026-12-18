"""Scenario construction, equilibrium (trim) solver and batched closed-loop
simulation with online performance metrics.

Batch layout: B = n_candidates * K_scenarios, element b -> candidate b // K,
scenario b % K. Exogenous signals are stored (T, Kw) with Kw in {1, K}.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .backend import Backend
from .controllers import BatchController

_NP = Backend("numpy")


# ----------------------------------------------------------------- scenarios
@dataclass
class ScenarioSet:
    name: str
    K: int
    t: np.ndarray
    r: np.ndarray
    w: dict
    events: list
    tl: np.ndarray            # time since last event (for local-time ITAE)
    params: dict              # name -> (K,)
    x_eq: np.ndarray          # (K, n)
    u_eq: np.ndarray          # (K,)
    y_eq: np.ndarray          # (K,)
    eq_ok: np.ndarray         # (K,) bool
    noise: np.ndarray | None = None  # (T, K)
    meta: dict = field(default_factory=dict)
    u_ctrl: np.ndarray | None = None  # (K,) trim bias KNOWN to the controller (nominal-model trim)
    x_ctrl: np.ndarray | None = None  # (K, n) state trim known to model-based controllers (LQI)
    traj_ok: np.ndarray | None = None  # (K,) plant can follow the whole scenario within actuator range

    def __post_init__(self):
        if self.u_ctrl is None:
            self.u_ctrl = self.u_eq.copy()
        if self.x_ctrl is None:
            self.x_ctrl = self.x_eq.copy()
        if self.traj_ok is None:
            self.traj_ok = np.ones(self.K, bool)

    @property
    def valid(self):
        """Scenarios usable for evaluating a controller (trim exists AND trajectory feasible)."""
        return self.eq_ok & self.traj_ok

    def subset(self, idx):
        idx = np.atleast_1d(idx)
        w = {k: (v[:, idx] if v.shape[1] == self.K else v) for k, v in self.w.items()}
        return ScenarioSet(self.name, len(idx), self.t, self.r, w, self.events, self.tl,
                           {k: v[idx] for k, v in self.params.items()}, self.x_eq[idx],
                           self.u_eq[idx], self.y_eq[idx], self.eq_ok[idx],
                           None if self.noise is None else self.noise[:, idx], dict(self.meta),
                           self.u_ctrl[idx], self.x_ctrl[idx], self.traj_ok[idx])

    def with_params(self, **over):
        """Copy with some parameters overridden (same trim; for parameters that do
        not change the equilibrium, e.g. a floating-feedback gain)."""
        import copy
        sc = copy.copy(self)
        sc.params = dict(self.params)
        for k, v in over.items():
            sc.params[k] = np.full(self.K, float(v))
        return sc


def sample_params(plant, K, rng, uncertain=True, include_nominal=True, spread=1.0, fixed=None):
    p = {k: np.full(K, float(v)) for k, v in plant.params.items()}
    if uncertain:
        for name, (lo, hi) in plant.uncertain.items():
            nom = float(plant.params[name])
            p[name] = rng.uniform(nom + spread * (lo - nom), nom + spread * (hi - nom), K)
        if include_nominal:
            for name in plant.uncertain:
                p[name][0] = float(plant.params[name])
    if fixed:
        for k, v in fixed.items():
            p[k] = np.full(K, float(v)) if np.isscalar(v) else np.asarray(v, float)
    return p


def local_time(t, events):
    times = sorted({0.0} | {float(e[0]) for e in events})
    tl = np.empty_like(t)
    j = 0
    for i, ti in enumerate(t):
        while j + 1 < len(times) and times[j + 1] <= ti + 1e-12:
            j += 1
        tl[i] = ti - times[j]
    return tl


def make_scenarios(plant, scenario, K=1, seed=0, uncertain=False, noise_std=0.0, spread=1.0,
                   include_nominal=True, fixed=None, T_final=None, params=None, ctrl_init="oracle",
                   check_traj=False):
    """Build K scenarios. ``ctrl_init='nominal'``: the controller's static trim bias
    is the trim of the NOMINAL model at the same (known) operating point, not the
    exact trim of the sampled plant (which the controller cannot know); the
    plant itself starts in its own steady state. ``check_traj``: flag scenarios
    whose plant cannot follow the reference within the actuator range."""
    rng = np.random.default_rng(seed)
    T_final = T_final or plant.scenario_T.get(scenario, plant.T_final)
    n_steps = int(round(T_final / plant.dt))
    t = np.arange(n_steps) * plant.dt
    p = params if params is not None else sample_params(plant, K, rng, uncertain, include_nominal, spread, fixed)
    sig = plant.signals(scenario, t, rng, K)
    w = {}
    for k, v in sig["w"].items():
        v = np.asarray(v, dtype=np.float64)
        w[k] = v[:, None] if v.ndim == 1 else v
        assert w[k].shape[1] in (1, K), f"signal {k} has bad width"
    r = np.asarray(sig["r"], dtype=np.float64)
    events = sig.get("events", [])
    w0 = {k: np.broadcast_to(v[0], (K,)).copy() for k, v in w.items()}
    x_eq, u_eq, ok = solve_equilibrium(plant, p, r[0], w0)
    y_eq = _NP.numpy(plant.output(_NP, [x_eq[:, i] for i in range(x_eq.shape[1])], p, _with_sd(plant, x_eq, p, w0)))
    noise = rng.normal(0.0, noise_std, (n_steps, K)) if noise_std > 0 else None
    u_ctrl, x_ctrl = u_eq.copy(), x_eq.copy()
    perturbed = uncertain or bool(fixed) or params is not None
    n_fallback = 0
    if ctrl_init == "nominal" and perturbed:
        pn = {k: np.full(K, float(v)) for k, v in plant.params.items()}
        for k in getattr(plant, "known_params", ()):   # measured parameters (e.g. head) are known
            pn[k] = np.asarray(p[k], float).copy()
        xn, un, okn = solve_equilibrium(plant, pn, r[0], w0)
        u_ctrl = np.where(okn, un, u_eq)
        x_ctrl = np.where(okn[:, None], xn, x_eq)
        n_fallback = int((~okn).sum())
    traj_ok = None
    if check_traj:
        traj_ok = plant.trajectory_feasible(t, r, w, p) & ok
    return ScenarioSet(scenario, K, t, r, w, events, local_time(t, events), p, x_eq, u_eq,
                       np.broadcast_to(y_eq, (K,)).copy(), ok, noise,
                       {"seed": seed, "uncertain": uncertain, "noise_std": noise_std, "spread": spread,
                        "ctrl_init": ctrl_init if perturbed else "exact", "ctrl_init_fallback": n_fallback},
                       u_ctrl, x_ctrl, traj_ok)


def refine_scenario(scen: ScenarioSet, plant, factor):
    """Same scenario on a ``factor`` times finer integration grid (for the dt
    convergence test): exogenous signals linearly interpolated, reference and
    local time interpolated, measurement noise held (ZOH). Returns (scen, plant)
    where plant is a shallow copy with dt/factor."""
    import copy
    pl = copy.copy(plant)
    pl.dt = plant.dt / factor
    n = len(scen.t) * factor
    t = np.arange(n) * pl.dt
    w = {k: np.column_stack([np.interp(t, scen.t, v[:, j], right=v[-1, j]) for j in range(v.shape[1])])
         for k, v in scen.w.items()}
    r = np.interp(t, scen.t, scen.r)
    tl = local_time(t, scen.events)
    noise = None if scen.noise is None else np.repeat(scen.noise, factor, axis=0)
    sc = ScenarioSet(scen.name, scen.K, t, r, w, scen.events, tl, scen.params, scen.x_eq, scen.u_eq, scen.y_eq,
                     scen.eq_ok, noise, dict(scen.meta), scen.u_ctrl, scen.x_ctrl, scen.traj_ok)
    return sc, pl


def constant_scenario(scen: ScenarioSet, plant, T_final):
    """Same parameters/equilibrium, constant reference and signals (relay test)."""
    n_steps = int(round(T_final / plant.dt))
    t = np.arange(n_steps) * plant.dt
    w = {k: np.repeat(v[:1], n_steps, axis=0) for k, v in scen.w.items()}
    r = np.full(n_steps, scen.r[0])
    return ScenarioSet("const", scen.K, t, r, w, [], t.copy(), scen.params, scen.x_eq, scen.u_eq,
                       scen.y_eq, scen.eq_ok, None, dict(scen.meta), scen.u_ctrl, scen.x_ctrl, scen.traj_ok)


def _with_sd(plant, x, p, w):
    w = dict(w)
    if plant.has_delay:
        xl = [x[:, i] for i in range(x.shape[1])] if isinstance(x, np.ndarray) and x.ndim == 2 else x
        w["sd"] = plant.delay_signal(_NP, xl, p, w)
    return w


# ------------------------------------------------------------ equilibrium
def solve_equilibrium(plant, p, r0, w0, iters=200, tol=1e-9):
    """Batched Levenberg-Marquardt on z=[x,u]: f(x,u)=0, y(x)=r0."""
    be = _NP
    xg, ug = plant.guess(p, r0, w0)
    K = len(np.atleast_1d(ug))
    n = len(xg)
    z = np.column_stack([np.broadcast_to(np.asarray(v, float), (K,)) for v in xg] +
                        [np.broadcast_to(np.asarray(ug, float), (K,))])
    sc = np.array(list(plant.x_scale) + [plant.u_scale], dtype=float)
    ysc = getattr(plant, "y_scale", 1.0)

    def F(zz):
        x = [zz[:, i] for i in range(n)]
        u = zz[:, n]
        w = dict(w0)
        if plant.has_delay:
            w["sd"] = plant.delay_signal(be, x, p, w)
        dx = plant.deriv(be, x, u, p, w)
        res = [np.asarray(dx[i]) * plant.dt / sc[i] for i in range(n)]
        res.append((np.asarray(plant.output(be, x, p, w)) - r0) / ysc)
        return np.column_stack([np.broadcast_to(v, (K,)) for v in res])

    mu = np.full(K, 1e-3)
    Fz = F(z)
    nrm = np.sum(Fz ** 2, axis=1)
    m = n + 1
    for _ in range(iters):
        if np.all(nrm < tol ** 2):
            break
        J = np.empty((K, m, m))
        for j in range(m):
            h = 1e-6 * sc[j]
            zp = z.copy(); zp[:, j] += h
            zm = z.copy(); zm[:, j] -= h
            J[:, :, j] = (F(zp) - F(zm)) / (2 * h)
        Js = J * sc[None, None, :]
        JTJ = np.einsum("kij,kil->kjl", Js, Js)
        g = np.einsum("kij,ki->kj", Js, Fz)
        A = JTJ + mu[:, None, None] * np.eye(m)[None]
        try:
            dz = -np.linalg.solve(A, g[..., None])[..., 0] * sc[None, :]
        except np.linalg.LinAlgError:
            dz = -np.einsum("kij,kj->ki", np.linalg.pinv(A), g) * sc[None, :]
        lim = 0.5 * sc[None, :]
        dz = np.clip(dz, -lim, lim)
        zn = z + dz
        with np.errstate(all="ignore"):
            Fn = F(zn)
            nn = np.sum(Fn ** 2, axis=1)
        acc = np.isfinite(nn) & (nn < nrm)
        z[acc], Fz[acc], nrm[acc] = zn[acc], Fn[acc], nn[acc]
        mu = np.where(acc, np.maximum(mu / 3, 1e-12), np.minimum(mu * 4, 1e8))
    # acceptance: state drift over the whole horizon < 0.1 % of its scale, output on target,
    # and the trim input inside the actuator range (infeasible operating points are excluded)
    with np.errstate(all="ignore"):
        Fz = F(z)
    drift = np.abs(Fz[:, :n]) * (plant.T_final / plant.dt)
    ok = (np.all(drift < 1e-3, axis=1) & (np.abs(Fz[:, n]) < 1e-6) & np.all(np.isfinite(z), axis=1)
          & (z[:, n] >= plant.u_min - 1e-9) & (z[:, n] <= plant.u_max + 1e-9))
    return z[:, :n], z[:, n], ok


# --------------------------------------------------------------- simulation
def rk4(plant, be, x, u, p, w, dt):
    k1 = plant.deriv(be, x, u, p, w)
    k2 = plant.deriv(be, [a + 0.5 * dt * b for a, b in zip(x, k1)], u, p, w)
    k3 = plant.deriv(be, [a + 0.5 * dt * b for a, b in zip(x, k2)], u, p, w)
    k4 = plant.deriv(be, [a + dt * b for a, b in zip(x, k3)], u, p, w)
    return [a + (dt / 6.0) * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip(x, k1, k2, k3, k4)]


class RelayController:
    """Relay with hysteresis for Astrom-Hagglund auto-tuning (same interface)."""

    def __init__(self, be, u_eq, action, amp, hyst, u_min, u_max, u_rate, dt):
        self.be, self.u_eq, self.a, self.d, self.h = be, u_eq, action, amp, hyst
        self.u_min, self.u_max, self.u_rate, self.dt = u_min, u_max, u_rate, dt
        self.state = be.ones(u_eq.shape)
        self.u = be.copy(u_eq)
        self.I = be.zeros(u_eq.shape)

    def step(self, r, y, gk=None, u_add=None):
        be = self.be
        e = r - y
        self.state = be.where(e > self.h, 1.0, be.where(e < -self.h, -1.0, self.state))
        u_cmd = self.u_eq + self.a * self.d * self.state
        if u_add is not None:
            u_cmd = u_cmd + u_add
        if np.isfinite(self.u_rate):
            u_cmd = self.u + be.clip(u_cmd - self.u, -self.u_rate * self.dt, self.u_rate * self.dt)
        self.u = be.clip(u_cmd, self.u_min, self.u_max)
        return self.u



    def reset_where(self, alive, u_eq):
        self.u = self.be.where(alive, self.u, u_eq)


def simulate(plant, scen: ScenarioSet, kind, theta, be: Backend | None = None, Tf=None,
             oust=(1e-3, 1e2, 5), record=False, controller=None, check_every=10, ff=False,
             ctrl_period=None, max_record=60000):
    """Closed-loop batched simulation.

    theta: (n, d) gains (ignored if ``controller`` given, then n=1).
    ff: add the plant's static feedforward (bumpless: u_eq + u_ff(t) - u_ff(0)).
    ctrl_period: controller sampling period (ZOH) if slower than the plant step.
    Returns dict of metrics reshaped to (n, K) (+ 'traces' if record).
    """
    be = be or _NP
    dt = plant.dt
    if controller is None:
        theta = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        n = theta.shape[0]
    else:
        n = 1
    K = scen.K
    B = n * K
    kidx_np = np.tile(np.arange(K), n)
    cidx_np = np.repeat(np.arange(n), K)
    kidx = be.index(kidx_np)
    zidx = be.index(np.zeros(B, dtype=np.int64))
    p = {k: be.asarray(v[kidx_np]) for k, v in scen.params.items()}
    W = {k: be.asarray(v) for k, v in scen.w.items()}
    widx = {k: (kidx if v.shape[1] == K and K > 1 else zidx) for k, v in scen.w.items()}
    noise = None if scen.noise is None else be.asarray(scen.noise)
    x = [be.asarray(scen.x_eq[kidx_np, i]) for i in range(scen.x_eq.shape[1])]
    x_eq = [be.copy(xi) for xi in x]
    u_eq = be.asarray(scen.u_eq[kidx_np])       # true trim: initial actuator position (plant in steady state)
    u_c0 = be.asarray(scen.u_ctrl[kidx_np])     # trim bias known to the controller (nominal model)
    y_eq = be.asarray(scen.y_eq[kidx_np])
    m_hold = 1 if not ctrl_period else max(1, int(round(ctrl_period / dt)))
    if controller is None:
        Tfc = Tf if Tf is not None else plant.Tf
        ctrl = plant.make_controller(be, kind, theta[cidx_np], dt * m_hold, be.copy(u_c0), y_eq, Tfc, oust)
        if ctrl is None:
            ctrl = BatchController(be, kind, theta[cidx_np], dt * m_hold, be.copy(u_c0), y_eq, plant.action,
                                   plant.u_min, plant.u_max, plant.u_rate, Tfc, oust, u_quant=plant.u_quant)
        if hasattr(ctrl, "set_output"):         # actuator starts where the plant is
            ctrl.set_output(u_eq)
        else:
            ctrl.u = be.copy(u_eq)
            if hasattr(ctrl, "pos"):
                ctrl.pos = be.copy(u_eq)
    else:
        ctrl = controller
    T = len(scen.t)
    r = scen.r
    tl = scen.tl
    t_ign = float(getattr(plant, "t_ignore", 0.0))

    # delay ring buffer
    if plant.has_delay:
        Dmax = int(np.ceil(plant.max_delay / dt)) + 2
        w0 = {k: W[k][0][widx[k]] for k in W}
        s0 = plant.delay_signal(be, x, p, w0)
        buf = be.zeros((B, Dmax)) + s0[:, None]
        rows = be.index(np.arange(B))
    uff0 = None

    itae = be.zeros(B); iae = be.zeros(B); ise = be.zeros(B)
    tv = be.zeros(B); ext = be.zeros(B); viol = be.zeros(B)
    emax = be.zeros(B)
    alive = be.ones(B) > 0
    nobody = be.bool_zeros(B)
    tfail = be.full(B, T * dt)
    u_prev = be.copy(u_eq)
    u = be.copy(u_eq)
    rec = {"y": [], "u": [], "r": [], "t": []} if record else None
    extra_rec = {} if record else None
    rec_every = max(1, int(np.ceil(T / max_record)))   # decimated traces for very long horizons (24 h)

    for k in range(T):
        tk = float(scen.t[k])
        w = {name: W[name][k][widx[name]] for name in W}
        if plant.has_delay:
            col = k % Dmax
            buf[:, col] = plant.delay_signal(be, x, p, w)
            tau = plant.delay_time(be, x, p, w)
            d = be.clip(tau / dt, 0.0, Dmax - 1.0)
            if be.is_torch:
                di = be.m.round(d).long()
            else:
                di = np.rint(d).astype(np.int64)
            w["sd"] = buf[rows, (col - di) % Dmax]
        y = plant.output(be, x, p, w)
        ym = y if noise is None else y + noise[k][kidx]
        if k % m_hold == 0:
            if ff and controller is None:
                uff = plant.feedforward(be, w, p, float(r[k]))
                if uff is not None:
                    if uff0 is None:
                        uff0 = uff
                    ctrl.u_eq = u_c0 + (uff - uff0)
            gk = plant.gain_schedule(be, x, ym, ctrl.u, p, w)
            kw = {}
            off = plant.actuator_offset(be, x, p, w)
            if off is not None:
                kw["u_add"] = off
            if getattr(ctrl, "needs_state", False):
                kw["x"] = x
                kw["w"] = w
                kw["p"] = p
            u = ctrl.step(float(r[k]), ym, gk, **kw)
        e = float(r[k]) - y
        ae = be.abs(e)
        act = alive if tk >= t_ign else nobody
        itae = itae + be.where(act, float(tl[k]) * ae * dt, 0.0)
        iae = iae + be.where(act, ae * dt, 0.0)
        ise = ise + be.where(act, e * e * dt, 0.0)
        emax = be.where(act, be.maximum(emax, ae), emax)
        tv = tv + be.where(act, be.abs(u - u_prev), 0.0)
        ext = ext + be.where(act, plant.extra(be, x, y, u, p, w) * dt, 0.0)
        viol = viol + be.where(act, plant.constraint(be, x, y, u, p, w) * dt, 0.0)
        u_prev = u
        if record and k % rec_every == 0:
            rec["y"].append(be.numpy(y)); rec["u"].append(be.numpy(u)); rec["r"].append(float(r[k]))
            rec["t"].append(tk)
            for nm, val in plant.record(be, x, y, u, p, w).items():
                extra_rec.setdefault(nm, []).append(be.numpy(val + 0.0 * y))
        x = rk4(plant, be, x, u, p, w, dt)
        if (k % check_every == 0) or k == T - 1:
            ok = plant.state_ok(be, x)
            newly = be.logical_and(alive, be.logical_not(ok))
            if be.any(newly):
                tfail = be.where(newly, tk, tfail)
                alive = be.logical_and(alive, ok)
                x = [be.where(alive, xi, xe) for xi, xe in zip(x, x_eq)]
                ctrl.reset_where(alive, u_eq)
                u = be.where(alive, u, u_eq)
                u_prev = be.where(alive, u_prev, u_eq)

    out = {
        "itae": itae, "iae": iae, "ise": ise, "tv": tv, "extra": ext, "viol": viol, "emax": emax,
        "tfail": tfail,
    }
    out = {k: be.numpy(v).reshape(n, K) for k, v in out.items()}
    out["failed"] = (~be.numpy(alive).astype(bool)).reshape(n, K)
    out["T_end"] = T * dt
    if record:
        Tr = len(rec["t"])
        tr = {"t": np.asarray(rec["t"]), "r": np.asarray(rec["r"]),
              "y": np.stack(rec["y"], 0).reshape(Tr, n, K), "u": np.stack(rec["u"], 0).reshape(Tr, n, K)}
        for nm, lst in extra_rec.items():
            tr[nm] = np.stack(lst, 0).reshape(Tr, n, K)
        out["traces"] = tr
    return out
