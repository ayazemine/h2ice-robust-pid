"""Study 2 - Idle / low-speed control of a lean-burn hydrogen internal
combustion engine (H2-ICE) with speed-dependent induction-to-power delay,
lean-mode torque-gain shifts and cycle-to-cycle combustion variation.

Mean-value engine model (per unit, 1 p.u. speed = 800 rpm idle, 1 p.u. torque =
max. idle-relevant indicated torque; base values listed in T10):
  p  : intake-manifold pressure [p.u. of ambient]
  N  : crankshaft speed          [p.u.]
  a  : throttle plate angle      [rad]
  dp/dt = c_m [ a_th (1 - cos a) PRI(p) - eta_v(N) N p ]                (filling / emptying)
  dN/dt = [ k_e g(lambda) eta_v p_d (1 + ccv) - T_L - (f0 + f1 N + f2 N^2) ] / J
  da/dt = (u - a) / tau_a                                               (electronic throttle)
  p_d(t) = p(t - tau_d),  tau_d = c_d 2 pi / (omega_idle N)              (induction-to-power delay)
  g(lambda) = (2/lambda)(1 - 0.3/lambda)/0.85  (indicated torque per unit trapped charge, =1 at lambda=2)
Indicated torque scales with trapped charge per cycle (~ manifold pressure),
not with port mass flow (Hendricks & Sorenson 1990; Cook & Powell 1988).
H2-specific aspects (Verhelst & Wallner 2009):
 (i)  torque per unit charge depends strongly on the lean-burn air-excess ratio;
      a lean-mode switch lambda 2.0 -> 2.6 removes ~20 % torque at constant air;
 (ii) abnormal combustion (pre-ignition / backfire) risk grows with equivalence
      ratio x load: constraint phi * p <= (phi p)_max;
 (iii) cycle-to-cycle variation CoV(IMEP) grows with lambda (held per firing);
 (iv) the delay is state dependent and grows at low idle.
The ECU knows its scheduled lambda TARGET lambda_cmd (not the actual lambda,
which carries mixture noise and an unknown offset), so the PID gains are
scheduled with 1/g(lambda_cmd) (standard torque-model-based scheduling); the
noisy actual lambda never enters the controller (no information leakage).
The ECU also knows the accessory loads it switches (A/C clutch, alternator,
steering pump) and lambda_cmd, so a static torque-model FEEDFORWARD of the
throttle (nominal model) is compared as '+FF'. All tuning and evaluation run
at the ECU task rate (10 ms, ZOH); T14 checks a 20 ms task.
Limitation: spark-advance (or fuel-quantity) torque actuation, the fast
actuator of production idle-speed control, is not modelled; the study is a
throttle-only (air-path) idle controller.
Manipulated: throttle command u (direct acting). Controlled: engine speed N.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pidopt.plant import Plant, Study  # noqa: E402
from pidopt.signals import ou, pwl  # noqa: E402

OMEGA_IDLE = 800 * 2 * np.pi / 60  # rad/s
T_FIRING = 2 * 60 / 800 / 4         # s between firings, 4-cyl 4-stroke at idle (37.5 ms)


def g_lambda(lam):
    return (2.0 / lam) * (1.0 - 0.3 / lam) / 0.85


class H2Engine(Plant):
    name = "Hydrogen ICE idle-speed loop"
    state_names = ["p", "N", "a"]
    x_scale = [0.3, 1.0, 0.5]
    u_scale = 0.5
    y_scale = 0.1
    y_label = "Engine speed (p.u.)"
    u_label = "Throttle (rad)"
    u_min, u_max, u_rate = 0.05, 1.4, 10.0
    action = 1.0
    dt = 0.002
    T_final = 15.0
    Tf = 0.03
    y_band = 0.01
    has_delay = True
    max_delay = 0.35
    extra_label = "Speed variation |dN/dt|"
    plot_vars = [("p", "Manifold p (p.u.)"), ("TL", "Load torque (p.u.)"), ("lam", "$\\lambda$ (-)")]

    params = {"c_m": 5.0, "a_th": 2.0, "J": 0.5, "k_e": 1.0, "f0": 0.1, "f1": 0.1, "f2": 0.05,
              "tau_a": 0.02, "c_d": 1.0, "lam_off": 0.0, "phiP_max": 0.40, "N_min": 0.75, "sched": 1.0}
    param_desc = {"c_m": "manifold filling rate constant (1/s), tau_m = 1/c_m at N=1",
                  "a_th": "throttle flow capacity (p.u.)",
                  "J": "rotational inertia (p.u. torque s / p.u. speed); base 800 rpm, 100 N m",
                  "k_e": "indicated-torque gain (p.u.)", "f0": "friction / accessory torque (cold-idle range)",
                  "f1": "viscous friction", "f2": "pumping / windage loss",
                  "tau_a": "throttle servo time constant (s)", "c_d": "delay in crank revolutions",
                  "lam_off": "deviation of actual lambda from ECU target (mixture uncertainty)",
                  "phiP_max": "abnormal-combustion limit on equivalence ratio x manifold pressure (0.40: outside the "
                              "steady-state envelope of the uncertainty box - nominal 0.30 at the 0.35 p.u. load peak, "
                              "98 % of random plants feasible - so it binds only in transients; 0.33 was violated at "
                              "steady state by 56 % of random plants and dominated the cost)",
                  "N_min": "stall-risk speed (p.u.)",
                  "sched": "ECU gain schedule with 1/g(lambda_cmd) on (1) / off (0, fixed-gain variant)"}
    uncertain = {"J": (0.4, 0.65), "c_m": (3.0, 8.0), "c_d": (0.8, 1.3), "lam_off": (-0.2, 0.2),
                 "f0": (0.1, 0.2), "f1": (0.08, 0.13), "k_e": (0.85, 1.1), "tau_a": (0.015, 0.04),
                 "a_th": (1.8, 2.2)}

    @staticmethod
    def _eta_v(N):
        return 0.75 + 0.25 * N  # =1 at idle; mild speed dependence of volumetric efficiency

    def _flow(self, be, p, a, prm):
        s = be.clip((p - 0.528) / 0.472, 0.0, 1.0)
        pri = be.sqrt(be.maximum(1.0 - s * s, 0.0) + 1e-9)
        return prm["a_th"] * (1.0 - be.cos(a)) * pri

    def _lam(self, be, w, prm):
        return be.maximum(w["lam"] + prm["lam_off"], 1.0)

    def deriv(self, be, x, u, prm, w):
        p, N, a = x
        N = be.maximum(N, 0.05)
        pd = w["sd"]
        Te = prm["k_e"] * g_lambda(self._lam(be, w, prm)) * self._eta_v(N) * pd * (1.0 + w["ccv"])
        Tfr = prm["f0"] + prm["f1"] * N + prm["f2"] * N * N
        dp = prm["c_m"] * (self._flow(be, p, a, prm) - self._eta_v(N) * N * p)
        dN = (Te - w["TL"] - Tfr) / prm["J"]
        da = (u - a) / prm["tau_a"]
        return [dp, dN, da]

    def output(self, be, x, p, w):
        return x[1]

    def delay_signal(self, be, x, p, w):
        return x[0]  # trapped charge per cycle ~ manifold pressure at intake-valve closing

    def delay_time(self, be, x, p, w):
        return p["c_d"] * 2 * np.pi / (OMEGA_IDLE * be.maximum(x[1], 0.3))

    def gain_schedule(self, be, x, y, u, p, w):
        gs = 1.0 / g_lambda(be.maximum(w["lam_cmd"], 1.0))  # ECU target lambda (known), not the actual one
        return be.where(p["sched"] > 0.5, gs, 1.0 + 0.0 * gs)  # 'sched'=0: fixed-gain variant (T24)

    def feedforward(self, be, w, p, r):
        """Static throttle feedforward from the NOMINAL torque model for the known
        accessory load and the scheduled lambda target (ECU information only)."""
        nom = self.params
        N = r + 0.0 * w["TL"]
        ev = self._eta_v(N)
        Te = w["TL"] + nom["f0"] + nom["f1"] * N + nom["f2"] * N * N
        pm = Te / (nom["k_e"] * g_lambda(be.maximum(w["lam_cmd"], 1.0)) * ev)
        c = be.clip(1.0 - ev * N * pm / nom["a_th"], -1.0, 1.0)
        a = be.m.arccos(c) if be.is_torch else np.arccos(c)
        return be.clip(a, self.u_min, self.u_max)

    def gain_schedule_eq(self, x_eq, u_eq, p):
        return 1.0 / g_lambda(2.0)

    def guess(self, p, r0, w0):
        K = len(p["J"])
        N = np.full(K, r0)
        lam = np.maximum(w0["lam"] + p["lam_off"], 1.0)
        ev = self._eta_v(N)
        Te = w0["TL"] + p["f0"] + p["f1"] * N + p["f2"] * N * N
        pm = Te / (p["k_e"] * g_lambda(lam) * ev)
        a = np.arccos(np.clip(1 - ev * N * pm / p["a_th"], -1, 1))
        if np.any(a > self.u_max):
            print(f"[warn] H2ICE trim guess: throttle {a.max():.2f} rad exceeds u_max", flush=True)
        return [pm, N, a], a

    def signals(self, scenario, t, rng, K):
        def loads(base, changes, ramp=0.1):     # accessory clutches engage over ~100 ms
            pts = [(0.0, base)]
            for tc, v in changes:
                pts += [(tc, pts[-1][1]), (tc + ramp, v)]
            pts.append((t[-1] + 1, pts[-1][1]))
            return pwl(t, pts)
        if scenario == "train":
            TL = loads(0.10, [(2.0, 0.25), (5.0, 0.35), (11.0, 0.20)])   # A/C on, steering pump, A/C off
            r = pwl(t, [(0, 1.0), (8.0, 1.0), (9.0, 1.15), (13.0, 1.15), (14.0, 1.0)])
            lam_cmd = np.full_like(t, 2.0)
            lam = lam_cmd[:, None] + ou(t, rng, 0.5, 0.03, K)
            ev = [(2.0, "dist"), (5.0, "dist"), (8.0, "ref"), (11.0, "dist"), (13.0, "ref")]
        elif scenario == "test":   # lean-burn mode switch + alternator load
            TL = loads(0.10, [(3.0, 0.22), (12.0, 0.10)])
            lam_cmd = pwl(t, [(0, 2.0), (6.0, 2.0), (6.2, 2.6), (10.0, 2.6), (10.2, 2.2), (15.1, 2.2)])
            lam = lam_cmd[:, None] + ou(t, rng, 0.5, 0.03, K)
            r = np.full_like(t, 1.0)
            ev = [(3.0, "dist"), (6.0, "dist"), (10.0, "dist"), (12.0, "dist")]
        elif scenario == "test_lowidle":  # low idle (longer delay) with load steps
            TL = loads(0.10, [(3.0, 0.28), (9.0, 0.12)])
            r = pwl(t, [(0, 1.0), (1.0, 1.0), (1.8, 0.85), (15.1, 0.85)])
            lam_cmd = np.full_like(t, 2.2)
            lam = lam_cmd[:, None] + ou(t, rng, 0.5, 0.03, K)
            ev = [(1.0, "ref"), (3.0, "dist"), (9.0, "dist")]
        else:
            raise ValueError(scenario)
        lam = np.broadcast_to(np.asarray(lam, float).reshape(len(t), -1), (len(t), K)).copy()
        # cycle-to-cycle variation, held per firing; CoV grows in very lean operation
        n_hold = max(1, int(round(T_FIRING / (t[1] - t[0]))))
        idx = np.arange(len(t)) // n_hold
        z = rng.standard_normal((idx[-1] + 1, K))[idx]
        ccv = (0.02 + 0.04 * np.maximum(lam - 2.0, 0.0)) * z
        return {"r": r, "w": {"TL": TL, "lam": lam, "lam_cmd": lam_cmd, "ccv": ccv}, "events": ev}

    def constraint(self, be, x, y, u, p, w):
        P, N = x[0], x[1]
        phi = 1.0 / self._lam(be, w, p)
        return (be.maximum(p["N_min"] - N, 0.0) / 0.05 + be.maximum(phi * P - p["phiP_max"], 0.0) / 0.02
                + be.maximum(N - 1.5, 0.0) / 0.05)

    def extra(self, be, x, y, u, p, w):
        if "sd" not in w:
            w = dict(w, sd=self.delay_signal(be, x, p, w))
        return be.abs(self.deriv(be, x, u, p, w)[1])

    def record(self, be, x, y, u, p, w):
        return {"p": x[0], "TL": w["TL"], "lam": w["lam"] + p["lam_off"]}

    def trace_metrics(self, tr, t):
        """Application metrics of idle-speed control (from recorded traces, nominal
        base 800 rpm): speed dip / flare, stall-risk exposure, speed roughness,
        abnormal-combustion exposure (phi * p above the pre-ignition / backfire
        limit) and throttle travel."""
        N, r, u = tr["y"], tr["r"], tr["u"]
        out = {"Min speed (rpm)": float(np.min(N) * 800.0),
               "Max dip (rpm)": float(np.max(r - N) * 800.0),
               "Max flare (rpm)": float(np.max(N - r) * 800.0),
               "Time N<N_min (%)": 100.0 * float(np.mean(N < self.params["N_min"])),
               "Max |dN/dt| (rpm/s)": float(np.max(np.abs(np.gradient(N, t))) * 800.0) if len(t) > 2 else np.nan,
               "Throttle travel (rad)": float(np.sum(np.abs(np.diff(u))))}
        if "p" in tr and "lam" in tr:
            phiP = tr["p"] / np.maximum(tr["lam"], 1.0)
            out["Max phi*p"] = float(np.max(phiP))
            out["Time phi*p>limit (%)"] = 100.0 * float(np.mean(phiP > self.params["phiP_max"]))
        return out

    def state_ok(self, be, x):
        ok = Plant.state_ok(self, be, x)
        p, N = x[0], x[1]
        return be.logical_and(ok, be.logical_and(be.logical_and(N > 0.2, N < 3.0),
                                                 be.logical_and(p > 0.0, p < 1.2)))


def build():
    return Study(
        key="S2",
        title="Hydrogen ICE idle-speed control",
        plant=H2Engine(),
        folder=os.path.dirname(os.path.abspath(__file__)),
        test_scenarios=["test", "test_lowidle"],
        w_u=0.05, w_x=0.05, w_v=50.0,
        abs_bounds={"Kp": 5.0, "Ki": 20.0, "Kd": 1.0},   # Kd cap 0.5 was active (T18: optimum ~0.54 with box x2)
        fallback_gains=[0.5, 1.0, 0.02],
        relay_amp=0.05, relay_hyst=0.002, relay_time=10.0,
        oust=(1e-3, 200.0, 5),
        sensitivity=["c_d", "J", "c_m", "lam_off", "k_e", "f0"],   # OAT (F8/T21); Morris (T20) covers all
        variants={"no_schedule": {"sched": 0.0}},   # fixed-gain PID re-tuned without the lambda schedule (T24)
        noise_levels=[0.0, 0.002, 0.005, 0.01, 0.02],
        mo_objectives=("itae", "extra"),
        ctrl_period=0.01,         # ECU task rate: tuning AND evaluation at 10 ms (ZOH)
        controller_period=0.02,   # slower ECU task in the implementability test (T14)
        notes="Torque from delayed trapped charge; gains scheduled with the ECU lambda TARGET; torque-model "
              "feedforward of known loads; 10 ms ECU rate; CCV disturbance; throttle-only (no spark actuation).",
    )
