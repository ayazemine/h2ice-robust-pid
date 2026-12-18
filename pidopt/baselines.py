"""Model-based benchmark: discrete LQI (LQR with integral action) designed on
the linearisation at the nominal operating point (delay-free model), with
full-state feedback, saturation/rate limits and integrator clamping. It is an
idealised upper-bound benchmark (all states measured, trim known)."""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm, solve_discrete_are


def lqi_gain(plant, lin, tau_i, dt=None):
    """Discrete LQI gain designed at the CONTROLLER sampling period ``dt`` (the
    same ZOH rate the PID family runs at), not at the plant integration step."""
    dt = dt or plant.dt
    A = lin["A"] + np.outer(lin["Bs"], lin["Cs"])  # delay-free
    B, C = lin["Bu"], lin["C"]
    n = A.shape[0]
    Aa = np.zeros((n + 1, n + 1)); Aa[:n, :n] = A; Aa[n, :n] = -C
    Ba = np.zeros((n + 1, 1)); Ba[:n, 0] = B
    M = np.zeros((n + 2, n + 2)); M[:n + 1, :n + 1] = Aa; M[:n + 1, n + 1:] = Ba
    E = expm(M * dt)
    Ad, Bd = E[:n + 1, :n + 1], E[:n + 1, n + 1:]
    xs = np.asarray(plant.x_scale, float)
    du = 0.5 * (plant.u_max - plant.u_min) if np.isfinite(plant.u_max - plant.u_min) else plant.u_scale
    ys = getattr(plant, "y_scale", 1.0)
    Q = np.diag(np.r_[1.0 / xs ** 2 * 1e-2, 1.0 / (ys * tau_i) ** 2])
    R = np.array([[1.0 / du ** 2]])
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return K[0]


class LQIController:
    needs_state = True

    def __init__(self, be, K, x_eq, u_eq, y_eq, plant, dt=None):
        self.be = be
        n = len(K) - 1
        self.Kx = [float(k) for k in K[:n]]
        self.Ki = float(K[n])
        self.x_eq, self.u_eq = x_eq, u_eq
        self.pl = plant
        self.dt = dt or plant.dt   # controller (ZOH) period
        self.xi = be.zeros(u_eq.shape)
        self.u = be.copy(u_eq)
        self.I = self.xi

    def step(self, r, y, gk=None, x=None, w=None, p=None, u_add=None):
        be, pl, dt = self.be, self.pl, self.dt
        e = r - y
        xi_new = self.xi + e * dt
        fb = 0.0
        for k, xi, xe in zip(self.Kx, x, self.x_eq):
            fb = fb + k * (xi - xe)
        if u_add is not None:
            fb = fb - u_add
        u_try = self.u_eq - fb - self.Ki * xi_new
        u_lim = u_try
        if np.isfinite(pl.u_rate):
            u_lim = self.u + be.clip(u_try - self.u, -pl.u_rate * dt, pl.u_rate * dt)
        u_lim = be.clip(u_lim, pl.u_min, pl.u_max)
        push = -self.Ki * e
        hold = be.logical_or(be.logical_and(u_try > u_lim + 1e-12, push > 0),
                             be.logical_and(u_try < u_lim - 1e-12, push < 0))
        self.xi = be.where(hold, self.xi, xi_new)
        u_cmd = self.u_eq - fb - self.Ki * self.xi
        if np.isfinite(pl.u_rate):
            u_cmd = self.u + be.clip(u_cmd - self.u, -pl.u_rate * dt, pl.u_rate * dt)
        self.u = be.clip(u_cmd, pl.u_min, pl.u_max)
        return self.u

    def reset_where(self, alive, u_eq):
        self.u = self.be.where(alive, self.u, u_eq)
        self.xi = self.be.where(alive, self.xi, 0.0)


def make_lqi(study, scen, be, tau_i, lin, period=None):
    """LQI with the trim KNOWN to the controller (nominal-model trim, ``scen.x_ctrl``/
    ``u_ctrl``); the actuator starts at the true trim (plant in steady state).
    ``period``: controller sampling period (default: the study's ``ctrl_period``,
    i.e. the SAME ZOH rate as the tuned PID family - a fair comparison)."""
    pl = study.plant
    period = period or study.ctrl_period or pl.dt
    K = lqi_gain(pl, lin, tau_i, dt=period)
    x_c = [be.asarray(scen.x_ctrl[:, i]) for i in range(scen.x_ctrl.shape[1])]
    ctrl = LQIController(be, K, x_c, be.asarray(scen.u_ctrl), be.asarray(scen.y_eq), pl, dt=period)
    ctrl.u = be.asarray(scen.u_eq)
    return ctrl, K


def lqi_simulate(study, scen, be, tau_i, lin, record=False, period=None):
    from .simulate import simulate
    period = period or study.ctrl_period
    ctrl, K = make_lqi(study, scen, be, tau_i, lin, period=period)
    return simulate(study.plant, scen, None, None, be, controller=ctrl, record=record,
                    ctrl_period=period), K


def tune_lqi(study, scen_nom, lin, norm, be):
    """Pick the integral weight from a grid by the nominal cost (5 simulations)."""
    from .objective import scenario_cost
    best = (np.inf, None)
    for f in (0.003, 0.01, 0.03, 0.1, 0.3):
        tau = f * study.plant.T_final
        try:
            m, _ = lqi_simulate(study, scen_nom.subset([0]), be, tau, lin)
            J = float(scenario_cost(study, m, norm)[0, 0])
        except Exception:  # noqa: BLE001
            J = np.inf
        if J < best[0]:
            best = (J, tau)
    return best[1]
