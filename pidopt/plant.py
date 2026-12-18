"""Base class for batched nonlinear plants and the Study container.

A plant is written once with backend functions (``be.exp`` ...) so it runs on
NumPy or PyTorch. State is a list of (B,) arrays. Parameters arrive as a dict
of (B,) arrays, exogenous signals at time t as a dict of (B,) arrays.
"""
from __future__ import annotations

from dataclasses import dataclass, field


import numpy as np


class Plant:
    name = "plant"
    state_names: list = []
    x_scale: list = []          # typical magnitude of each state (Newton scaling)
    u_scale = 1.0
    y_label = "y"
    u_label = "u"
    u_min = -np.inf
    u_max = np.inf
    u_rate = np.inf             # actuator rate limit (units/s)
    action = 1.0                # +1 direct, -1 reverse acting
    dt = 0.01
    T_final = 10.0
    Tf = 0.01                   # derivative filter time constant (s)
    has_delay = False
    params: dict = {}
    uncertain: dict = {}        # name -> (low, high) absolute values

    # ---- dynamics -----------------------------------------------------------
    def deriv(self, be, x, u, p, w):
        raise NotImplementedError

    def output(self, be, x, p, w):
        raise NotImplementedError

    def guess(self, p, r0, w0):
        """Initial guess for the equilibrium: returns (list of (K,) np arrays, (K,) u)."""
        raise NotImplementedError

    def signals(self, scenario: str, t: np.ndarray, rng: np.random.Generator, K: int) -> dict:
        """Return {'r': (T,), 'w': {name: (T,) or (T,K)}, 'events': [(time, 'ref'|'dist'), ...]}"""
        raise NotImplementedError

    # ---- optional hooks ---------------------------------------------------
    def constraint(self, be, x, y, u, p, w):
        """Normalised instantaneous constraint violation (>=0)."""
        return be.zeros(y.shape)

    def extra(self, be, x, y, u, p, w):
        """Instantaneous plant-specific secondary cost (integrated over time)."""
        return be.zeros(y.shape)

    extra_label = "extra"

    def record(self, be, x, y, u, p, w):
        return {}

    def state_ok(self, be, x):
        ok = None
        for xi in x:
            f = be.isfinite(xi)
            ok = f if ok is None else be.logical_and(ok, f)
        return ok

    def gain_schedule(self, be, x, y, u, p, w):
        return None

    def gain_schedule_eq(self, x_eq, u_eq, p):
        return 1.0

    # delay hooks (signal s(x) is delayed by tau(x) seconds and given as w['sd'])
    def delay_signal(self, be, x, p, w):
        raise NotImplementedError

    def delay_time(self, be, x, p, w):
        raise NotImplementedError

    max_delay = 0.0
    t_ignore = 0.0              # run-in time excluded from all metrics (s)
    scenario_T: dict = {}       # per-scenario horizon override, e.g. {"test_daily": 86400}

    def feedforward(self, be, w, p, r):
        """Optional static feedforward u_ff(w, r) (absolute actuator value) or None."""
        return None

    def trace_metrics(self, tr, t):
        """Optional extra application metrics computed from recorded traces."""
        return {}

    def combine_trace_metrics(self, dicts):
        """Combine per-seed application metrics (default: mean over seeds)."""
        keys = dicts[0].keys() if dicts else []
        return {k: float(np.nanmean([d[k] for d in dicts])) for k in keys}

    # ---- optional paper material (study-specific figures / tables) ----------
    scenario_desc: dict = {}    # scenario name -> short description (written as a table, T25)

    def model_figures(self, fig_dir):
        """Optional static model-characteristic figures (e.g. hill chart), written once."""
        return None

    def scenario_figures(self, traces_by_label, scenario, fig_dir):
        """Optional application-specific figures from the recorded traces of one
        scenario; ``traces_by_label[label]`` is the dict returned by ``simulate``
        (arrays (T, K) with K disturbance seeds, 't' and 'r' (T,))."""
        return None

    # ---- actuator-side hooks ----------------------------------------------
    u_quant = 0.0               # actuator quantisation step (e.g. rod-drive steps); 0 = continuous

    def actuator_offset(self, be, x, p, w):
        """Optional additive term applied to the controller output BEFORE the
        rate limit / saturation (so it is limited and seen by anti-windup),
        e.g. floating feedback in S4. None = no offset."""
        return None

    def make_controller(self, be, kind, theta_np, dt, u_eq, y_eq, Tf, oust):
        """Plant-specific controller kinds (e.g. cascade, rod programme). Return
        None for the generic PID/PID2F/FOPID controller."""
        return None

    # ---- what the controller knows about the plant ---------------------------
    # uncertain parameters that are MEASURED in practice (e.g. the reservoir level of a hydro
    # unit): the nominal-model trim bias of the controller (ctrl_init='nominal') and the
    # feedforward may use their true values; all other uncertain parameters stay unknown
    known_params: tuple = ()

    # ---- feasibility of the operating trajectory -----------------------------
    u_margin = 0.0              # required actuator margin (fraction of range) along the trajectory
    feas_points = 24            # quasi-static trim checks along the scenario
    feas_constraint = True      # a scenario whose quasi-static trim VIOLATES the plant constraint is plant-infeasible

    def trajectory_feasible(self, t, r, w, p):
        """(K,) bool: can the plant (with its own parameters) follow the scenario
        at all with the available actuator range? Default: quasi-static trims at
        ``feas_points`` instants (exogenous signals and reference at that instant)
        must exist and lie inside [u_min, u_max] shrunk by ``u_margin``; with
        ``feas_constraint`` the trim must also satisfy the plant constraint (a
        constraint violated at steady state cannot be avoided by any controller).
        Scenarios that fail are plant-infeasible and are excluded/reported
        separately so that plant infeasibility is never charged to the controller."""
        from .simulate import _NP, _with_sd, solve_equilibrium
        K = len(next(iter(p.values())))
        ok = np.ones(K, bool)
        span = self.u_max - self.u_min
        m = self.u_margin * span if np.isfinite(span) else 0.0
        idx = np.unique(np.linspace(0, len(t) - 1, self.feas_points).round().astype(int))
        for i in idx:
            wi = {k: np.broadcast_to(v[i], (K,)).copy() for k, v in w.items()}
            x, u, good = solve_equilibrium(self, p, float(r[i]), wi, iters=80)
            ok &= good & (u >= self.u_min + m - 1e-9) & (u <= self.u_max - m + 1e-9)
            if self.feas_constraint:
                xl = [x[:, j] for j in range(x.shape[1])]
                wsd = _with_sd(self, x, p, wi)
                y = self.output(_NP, xl, p, wsd)
                c = np.asarray(_NP.numpy(self.constraint(_NP, xl, y, u, p, wsd)), float)
                ok &= ~(np.isfinite(c) & (c > 1e-9))   # trims that do not exist are already rejected above
        return ok


@dataclass
class Study:
    key: str
    title: str
    plant: Plant
    folder: str
    train_scenario: str = "train"
    test_scenarios: list = field(default_factory=lambda: ["test"])
    w_u: float = 0.1           # weight on normalised control effort (TV)
    w_x: float = 0.0           # weight on normalised plant-specific extra cost
    w_v: float = 50.0          # weight on constraint violation integral
    fail_penalty: float = 1e3
    risk: str = "mean_std"     # robust aggregation: mean | mean_std | cvar | worst
    risk_kappa: float = 1.0
    cvar_alpha: float = 0.8
    bound_mult: dict = field(default_factory=lambda: {"Kp": 4.0, "Ki": 6.0, "Kd": 4.0})
    abs_bounds: dict = field(default_factory=dict)  # fallback absolute upper bounds
    frac_bounds: tuple = ((0.5, 1.5), (0.5, 1.5))   # lambda, mu
    fallback_gains: list = field(default_factory=list)  # PID gains used if relay fails
    relay_amp: float = 0.1     # relay amplitude as fraction of (u_max-u_min)
    relay_hyst: float = 0.0    # relay hysteresis in output units
    relay_time: float = None   # relay experiment duration
    industry: dict = field(default_factory=dict)  # name -> PID theta (literature baseline)
    oust: tuple = (1e-3, 1e2, 5)
    sensitivity: list = field(default_factory=list)  # parameter names for OAT sweeps
    noise_levels: list = field(default_factory=lambda: [0.0])  # measurement noise std (y units)
    mo_objectives: tuple = ("itae", "tv")  # NSGA-II objective pair
    track: str = "itae"        # tracking metric in the cost: itae | iae | ise
    train_noise: float = 0.0   # measurement noise std used during tuning
    nominal_K: int = 1         # disturbance realisations (seeds) in the nominal objective
    mc_scenarios: list = None  # scenarios for out-of-sample Monte Carlo (default: train + tests)
    controller_period: float = None  # slower ZOH controller rate for the implementability test
    param_sets: dict = field(default_factory=dict)  # named fixed-parameter cases (e.g. BOC/MOC/EOC)
    pid2f_Tf: tuple = None     # bounds of the tuned derivative filter (default [dt, 20 Tf])
    ctrl_init: str = "nominal"  # controller trim bias: "nominal" (nominal-model trim, realistic) | "oracle"
    ctrl_period: float = None  # controller sampling period (ZOH) used EVERYWHERE (tuning + evaluation)
    extra_kinds: list = field(default_factory=list)  # plant-specific tuned controller kinds (e.g. cascade)
    extra_bounds: dict = field(default_factory=dict)  # kind -> (lb, ub) for extra_kinds
    domain_baselines: dict = field(default_factory=dict)  # label -> (kind, theta[, opts]) industrial baselines
    trace_seeds: int = 1       # disturbance seeds per scenario for application metrics in T3 (e.g. DEL)
    hv_ref: tuple = (2.0, 2.0)  # FIXED hypervolume reference point (normalised objectives; 1 = TL baseline)
    variants: dict = field(default_factory=dict)  # name -> {param: value}: controller-structure variants re-tuned (T24)
    notes: str = ""
