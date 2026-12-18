"""Classical baselines: Astrom-Hagglund relay auto-tuning followed by
Ziegler-Nichols (ultimate-gain) and Tyreus-Luyben rules. Also builds the
search-space bounds and the normalisation constants of the cost function."""
from __future__ import annotations

import numpy as np

from .backend import Backend
from .simulate import RelayController, constant_scenario, simulate

_NP = Backend("numpy")


def relay_test(study, scen_nom):
    pl = study.plant
    T_relay = study.relay_time or min(pl.T_final, 400 * pl.dt * 50)
    sc = constant_scenario(scen_nom.subset([0]), pl, T_relay)
    amp = study.relay_amp * (pl.u_max - pl.u_min)
    u_eq = _NP.asarray(sc.u_eq)
    ctrl = RelayController(_NP, u_eq, pl.action, amp, study.relay_hyst, pl.u_min, pl.u_max, pl.u_rate, pl.dt)
    out = simulate(pl, sc, None, None, _NP, controller=ctrl, record=True)
    if out["failed"][0, 0]:
        return None
    y = out["traces"]["y"][:, 0, 0]
    u = out["traces"]["u"][:, 0, 0]
    t = out["traces"]["t"]
    half = len(y) // 2
    yy = y[half:] - np.mean(y[half:])
    cross = np.where((yy[:-1] < 0) & (yy[1:] >= 0))[0]
    if len(cross) < 4:
        return None
    Pu = float(np.mean(np.diff(t[half:][cross])))
    a = 0.5 * (np.max(y[half:]) - np.min(y[half:]))
    d_eff = 0.5 * (np.max(u[half:]) - np.min(u[half:]))  # actual relay amplitude (after limits)
    if a <= 0 or d_eff <= 0:
        return None
    Ku = 4.0 * d_eff / (np.pi * np.sqrt(max(a ** 2 - study.relay_hyst ** 2, 1e-30)))
    return {"Ku": float(Ku), "Pu": Pu, "a": float(a), "d": float(d_eff)}


def zn_tl(relay):
    Ku, Pu = relay["Ku"], relay["Pu"]
    kp = 0.6 * Ku
    zn = [kp, kp / (Pu / 2.0), kp * Pu / 8.0]
    kp = Ku / 2.2
    tl = [kp, kp / (2.2 * Pu), kp * Pu / 6.3]
    return {"ZN": zn, "TL": tl}


def make_bounds(study, kind, base_pid, wc=None, box=1.0):
    """Search box. Gain upper bounds are multiples of the Tyreus-Luyben gains
    (data-driven, plant-scale invariant), capped by ``abs_bounds``; a zero or
    missing base gain falls back to the absolute bound (never collapses to 0).

    FOPID: |Ki s^-lam| and |Kd s^mu| scale with w^(1-lam) and w^(mu-1) relative to
    the integer-order terms, so equal gain bounds would give FOPID a different
    effective search box than PID. The FOPID Ki/Kd bounds are therefore
    normalised at the crossover proxy ``wc`` (relay ultimate frequency 2 pi/Pu):
    ub_Ki,F = ub_Ki,PID * max_lam wc^(lam-1),  ub_Kd,F = ub_Kd,PID * max_mu wc^(1-mu),
    i.e. at wc the largest admissible FOPID term equals the largest PID term.
    ``box`` scales all gain upper bounds (search-box sensitivity, T18)."""
    ub = []
    for k, name in enumerate(["Kp", "Ki", "Kd"]):
        if base_pid is not None and base_pid[k] > 0:
            b = study.bound_mult[name] * base_pid[k]
            if name in study.abs_bounds:
                b = min(b, study.abs_bounds[name])
        else:
            b = study.abs_bounds[name]
        ub.append(float(b) * box)
    lb = [0.0, 0.0, 0.0]
    if kind == "FOPID":
        (l0, l1), (m0, m1) = study.frac_bounds
        if wc is not None and np.isfinite(wc) and wc > 0:
            ub[1] *= max(wc ** (l0 - 1.0), wc ** (l1 - 1.0))
            ub[2] *= max(wc ** (1.0 - m0), wc ** (1.0 - m1))
        lb += [l0, m0]
        ub += [l1, m1]
    elif kind == "PID2F":
        pl = study.plant
        t0, t1 = study.pid2f_Tf or (pl.dt, 20.0 * pl.Tf)
        lb += [t0, 0.0]
        ub += [t1, 1.2]
    elif kind in study.extra_bounds:   # plant-specific kinds (e.g. cascade): bounds given by the study
        lo, hi = study.extra_bounds[kind]
        return np.array(lo, float), np.array(hi, float) * box
    return np.array(lb, float), np.array(ub, float)


def normalisation(study, scen_nom, theta_pid):
    m = simulate(study.plant, scen_nom.subset([0]), "PID", np.asarray([theta_pid]), _NP, oust=study.oust,
                 ctrl_period=study.ctrl_period)
    ok = not m["failed"][0, 0]
    def _g(k):
        v = float(m[k][0, 0])
        return v if (ok and np.isfinite(v) and v > 1e-12) else 1.0
    return {"itae": _g("itae"), "tv": _g("tv"), "extra": _g("extra"), "iae": _g("iae"), "ise": _g("ise")}, ok
