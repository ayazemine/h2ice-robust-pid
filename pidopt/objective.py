"""Fitness functions (single- and bi-objective, nominal or scenario-robust)."""
from __future__ import annotations

import numpy as np

from .simulate import simulate


def aggregate(J, risk="mean", kappa=1.0, alpha=0.8):
    """Aggregate per-scenario costs J (n, K) into (n,)."""
    if J.shape[1] == 1 or risk == "mean":
        return J.mean(axis=1)
    if risk == "mean_std":
        return J.mean(axis=1) + kappa * J.std(axis=1)
    if risk == "worst":
        return J.max(axis=1)
    if risk == "cvar":
        q = np.quantile(J, alpha, axis=1, keepdims=True)
        tail = np.where(J >= q, J, np.nan)
        return np.nanmean(tail, axis=1)
    raise ValueError(risk)


def _squash(J, F):
    """Monotone map of a finite non-failed cost into [0, F): identity up to F/2,
    then an exponential approach to F. Guarantees that ANY non-failed candidate
    (however large its constraint-violation integral) is better than ANY failed
    one, whose cost is >= F (lexicographic ordering: failure > violation > performance)."""
    c = 0.5 * F
    over = np.maximum(J - c, 0.0)
    return np.where(J <= c, J, c + (F - c) * (1.0 - np.exp(-over / (F - c))))


def _fail_cost(study, m):
    """Failure cost in [F, 2F): earlier failure -> larger cost."""
    return study.fail_penalty * (1.0 + (m["T_end"] - m["tfail"]) / m["T_end"])


def scenario_cost(study, m, norm):
    """Per-scenario scalar cost J (n,K) from a metrics dict (lexicographic failure penalty)."""
    trk = study.track
    F = study.fail_penalty
    J = (m[trk] / norm[trk] + study.w_u * m["tv"] / norm["tv"] +
         study.w_x * m["extra"] / norm["extra"] + study.w_v * m["viol"])
    J = np.where(np.isfinite(J), _squash(np.maximum(J, 0.0), F), 2 * F)
    return np.where(m["failed"], _fail_cost(study, m), J)


def objective_parts(study, m, norm):
    """Normalised parts used for multi-objective optimisation (n,K) each
    (same lexicographic failure handling as ``scenario_cost``)."""
    F = study.fail_penalty
    v = study.w_v * m["viol"]
    parts = {
        "itae": m["itae"] / norm["itae"] + v,
        "tv": m["tv"] / norm["tv"] + v,
        "extra": m["extra"] / norm["extra"] + v,
        "iae": m["iae"] / norm.get("iae", 1.0) + v,
        "ise": m["ise"] / norm.get("ise", 1.0) + v,
    }
    out = {}
    for k, x in parts.items():
        x = np.where(np.isfinite(x), _squash(np.maximum(x, 0.0), F), 2 * F)
        out[k] = np.where(m["failed"], _fail_cost(study, m), x)
    return out


class Objective:
    def __init__(self, study, kind, scen, be, norm, max_batch=4096, risk=None, ff=False):
        self.study, self.kind, self.scen, self.be, self.norm = study, kind, scen, be, norm
        self.ff = ff
        self.max_batch = max_batch
        self.risk = risk or (study.risk if scen.K > 1 else "mean")
        self.n_sims = 0

    def metrics(self, X):
        X = np.atleast_2d(X)
        nc = max(1, self.max_batch // self.scen.K)
        outs = []
        for i in range(0, len(X), nc):
            outs.append(simulate(self.study.plant, self.scen, self.kind, X[i:i + nc], self.be,
                                 oust=self.study.oust, ff=self.ff, ctrl_period=self.study.ctrl_period))
            self.n_sims += len(X[i:i + nc]) * self.scen.K
        m = {}
        for k in outs[0]:
            if k == "T_end":
                m[k] = outs[0][k]
            elif k != "traces":
                m[k] = np.concatenate([o[k] for o in outs], axis=0)
        return m

    def __call__(self, X):
        m = self.metrics(X)
        J = scenario_cost(self.study, m, self.norm)
        return aggregate(J, self.risk, self.study.risk_kappa, self.study.cvar_alpha)


class BiObjective(Objective):
    def __call__(self, X):
        m = self.metrics(X)
        parts = objective_parts(self.study, m, self.norm)
        a, b = self.study.mo_objectives
        return np.column_stack([
            aggregate(parts[a], self.risk, self.study.risk_kappa, self.study.cvar_alpha),
            aggregate(parts[b], self.risk, self.study.risk_kappa, self.study.cvar_alpha),
        ])
