"""Batched discrete-time PID, 2-DOF PIDF and FOPID controllers.

* PID:   u = u_eq + a*gk*[Kp*e + Ki*int(e) + D],   D = Kd s/(Tf s+1) acting on -y
* PID2F: u = u_eq + a*gk*[Kp*(b r - y) + Ki*int(e) + D] with the derivative filter
         Tf and set-point weight b tuned (5 parameters, same count as FOPID)
* FOPID: u = u_eq + a*gk*[Kp*e + Ki*D^-lam e + Kd*D^mu (-y)]
  realised as  D^-lam e = (1/s) s^(1-lam) e  and  D^mu y = s s^(mu-1) y,
  where s^alpha (|alpha|<1) is the Oustaloup recursive approximation in
  parallel (partial-fraction) form, discretised exactly (ZOH) per mode.

Derivative acts on the measurement (no derivative kick). Anti-windup is
conditional integration against the TRUE actuator value, i.e. after both the
rate limit and the saturation. a = +/-1 is the plant action, gk an optional
gain schedule (>0). ``u_eq`` may be updated online by a feedforward term.
"""
from __future__ import annotations

import numpy as np

PARAM_NAMES = {
    "PID": ["Kp", "Ki", "Kd"],
    "PID2F": ["Kp", "Ki", "Kd", "Tf", "b"],
    "FOPID": ["Kp", "Ki", "Kd", "lambda", "mu"],
}


def n_params(kind: str) -> int:
    return len(PARAM_NAMES[kind])


# ---------------------------------------------------------------- Oustaloup
def oustaloup_zpk(alpha: np.ndarray, wb: float, wh: float, N: int):
    """Zeros/poles (factors (s+z)/(s+p)) and gain of the Oustaloup approximation
    of s^alpha on [wb, wh]; alpha shape (B,)."""
    alpha = np.asarray(alpha, dtype=np.float64)[:, None]
    k = np.arange(-N, N + 1, dtype=np.float64)[None, :]
    M = 2 * N + 1
    r = wh / wb
    z = wb * r ** ((k + N + 0.5 * (1 - alpha)) / M)
    p = wb * r ** ((k + N + 0.5 * (1 + alpha)) / M)
    K = wh ** alpha[:, 0]
    return z, p, K


def oustaloup_residues(alpha, wb, wh, N):
    """Continuous parallel form s^alpha ~ K (1 + sum R_k/(s+p_k))."""
    z, p, K = oustaloup_zpk(alpha, wb, wh, N)
    num = np.prod(z[:, None, :] - p[:, :, None], axis=2)
    diff = p[:, None, :] - p[:, :, None]
    M = p.shape[1]
    diff[:, np.arange(M), np.arange(M)] = 1.0
    R = num / np.prod(diff, axis=2)
    return p, R, K


def oustaloup_parallel(alpha, wb, wh, N, dt):
    p, R, K = oustaloup_residues(alpha, wb, wh, N)
    phi = np.exp(-p * dt)
    gam = (1.0 - phi) / p
    return phi, gam, R, K


def oust_band(oust, dt):
    wb, wh, N = oust
    return wb, min(wh, 0.5 * np.pi / dt), N


class _OustFilter:
    def __init__(self, be, alpha_np, wb, wh, N, dt):
        phi, gam, R, K = oustaloup_parallel(alpha_np, wb, wh, N, dt)
        self.be = be
        self.phi, self.gam, self.R = be.asarray(phi), be.asarray(gam), be.asarray(R)
        self.K = be.asarray(K)
        self.x = be.zeros(phi.shape)

    def step(self, v):
        be = self.be
        self.x = self.phi * self.x + self.gam * v[:, None]
        return self.K * (v + be.sum(self.R * self.x, axis=1))

    def reset_where(self, mask):
        self.x = self.be.where(mask[:, None], self.x, 0.0)


# ------------------------------------------------------------- controller
class BatchController:
    needs_state = False

    def __init__(self, be, kind, theta_np, dt, u_eq, y_eq, action, u_min, u_max, u_rate,
                 Tf, oust=(1e-3, 1e2, 5), u_quant=0.0):
        """theta_np: (B, n_params) numpy; u_eq, y_eq: backend (B,) arrays.
        u_quant > 0: actuator moves in discrete steps (e.g. control-rod steps)."""
        self.be, self.kind, self.dt = be, kind, dt
        self.u_quant = float(u_quant or 0.0)
        th = np.asarray(theta_np, dtype=np.float64)
        self.Kp = be.asarray(th[:, 0])
        self.Ki = be.asarray(th[:, 1])
        self.Kd = be.asarray(th[:, 2])
        self.a = float(action)
        self.u_min, self.u_max, self.u_rate = u_min, u_max, u_rate
        if kind == "PID2F":
            Tfv = np.maximum(th[:, 3], 1e-9)
            self.b = be.asarray(th[:, 4])
        else:
            Tfv = np.full(th.shape[0], float(Tf))
            self.b = None
        self.c1 = be.asarray(Tfv / (Tfv + dt))
        self.c2 = be.asarray(1.0 / (Tfv + dt))
        self.u_eq = u_eq
        self.y_eq = y_eq
        B = th.shape[0]
        self.I = be.zeros(B)
        self.D = be.zeros(B)
        self.u = be.copy(u_eq)
        self.u_cont = be.copy(u_eq)
        self.yd_prev = be.zeros(B)
        self.frac = kind == "FOPID"
        if self.frac:
            wb, wh, N = oust_band(oust, dt)
            lam, mu = th[:, 3], th[:, 4]
            self.f_int = _OustFilter(be, 1.0 - lam, wb, wh, N, dt)
            self.f_der = _OustFilter(be, mu - 1.0, wb, wh, N, dt)

    def set_output(self, u):
        """Set the actuator position (e.g. plant in steady state at its true trim)."""
        self.u = self.be.copy(u)
        self.u_cont = self.be.copy(u)

    def _limit(self, u_try):
        """Rate limit + saturation of the CONTINUOUS actuator demand (returned; used by the
        anti-windup). Quantisation (stepping drive) is applied separately in ``_quantise``."""
        be, dt = self.be, self.dt
        if self.u_rate is not None and np.isfinite(self.u_rate):
            u_try = self.u_cont + be.clip(u_try - self.u_cont, -self.u_rate * dt, self.u_rate * dt)
        return be.clip(u_try, self.u_min, self.u_max)

    def _quantise(self, u_cont):
        """Stepping actuator: the output moves only by whole steps towards the continuous
        (rate-limited) demand, so slow demands still move the rod step by step."""
        if self.u_quant <= 0:
            return u_cont
        be, q = self.be, self.u_quant
        n = (u_cont - self.u) / q
        n = be.m.trunc(n) if be.is_torch else np.trunc(n)
        return self.u + n * q

    def step(self, r, y, gk=None, u_add=None):
        be, dt = self.be, self.dt
        e = r - y
        g = 1.0 if gk is None else gk
        yd = y - self.y_eq
        if self.frac:
            e_i = self.f_int.step(e)
            yd = self.f_der.step(yd)
        else:
            e_i = e
        self.D = self.c1 * self.D - self.Kd * self.c2 * (yd - self.yd_prev)
        self.yd_prev = yd
        if self.b is not None:
            P = self.Kp * (self.b * (r - self.y_eq) - (y - self.y_eq))
        else:
            P = self.Kp * e
        I_new = self.I + g * self.Ki * e_i * dt
        base = self.u_eq if u_add is None else self.u_eq + u_add   # offset is limited with the PID output
        u_try = base + self.a * (g * P + I_new + g * self.D)
        u_lim = self._limit(u_try)
        push = self.a * e_i
        hold = be.logical_or(be.logical_and(u_try > u_lim + 1e-12, push > 0),
                             be.logical_and(u_try < u_lim - 1e-12, push < 0))
        self.I = be.where(hold, self.I, I_new)
        self.u_cont = self._limit(base + self.a * (g * P + self.I + g * self.D))
        self.u = self._quantise(self.u_cont)
        return self.u

    def reset_where(self, alive, u_eq):
        be = self.be
        self.u = be.where(alive, self.u, u_eq)
        self.u_cont = be.where(alive, self.u_cont, u_eq)
        self.I = be.where(alive, self.I, 0.0)
        self.D = be.where(alive, self.D, 0.0)
        self.yd_prev = be.where(alive, self.yd_prev, 0.0)
        if self.frac:
            self.f_int.reset_where(alive)
            self.f_der.reset_where(alive)


def oustaloup_freq(alpha, s, wb, wh, N):
    """Frequency response of the IMPLEMENTED Oustaloup approximation of s^alpha
    (parallel form K (1 + sum R_k/(s+p_k)))."""
    p, R, K = oustaloup_residues(np.array([alpha]), wb, wh, N)
    p, R, K = p[0], R[0], float(K[0])
    return K * (1.0 + np.sum(R[None, :] / (s[:, None] + p[None, :]), axis=1))


def controller_freq(kind, theta, w, Tf, oust=None, dt=None):
    """Feedback-path C(jw) (without action sign / gain schedule).
    For FOPID, if ``oust`` and ``dt`` are given the Oustaloup approximation that
    is actually implemented is used (consistent with the closed-loop poles of
    T5); otherwise the ideal s^alpha."""
    s = 1j * np.asarray(w, dtype=float)
    Kp, Ki, Kd = theta[0], theta[1], theta[2]
    if kind == "PID":
        return Kp + Ki / s + Kd * s / (Tf * s + 1)
    if kind == "PID2F":
        return Kp + Ki / s + Kd * s / (theta[3] * s + 1)
    lam, mu = theta[3], theta[4]
    if oust is not None and dt is not None:
        wb, wh, N = oust_band(oust, dt)
        Oi = oustaloup_freq(1.0 - lam, s, wb, wh, N)
        Od = oustaloup_freq(mu - 1.0, s, wb, wh, N)
        return Kp + Ki * Oi / s + Kd * s * Od / (Tf * s + 1)
    return Kp + Ki * s ** (-lam) + Kd * s ** mu / (Tf * s + 1)
