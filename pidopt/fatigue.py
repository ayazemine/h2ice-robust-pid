"""Rainflow counting (ASTM E1049, 3-point algorithm) and damage-equivalent loads."""
from __future__ import annotations

import numpy as np


def _reversals(x):
    x = np.asarray(x, float)
    d = np.diff(x)
    keep = np.r_[True, (d[1:] * d[:-1]) < 0, True] if len(x) > 2 else np.ones(len(x), bool)
    nz = np.r_[True, d != 0]
    return x[keep & nz] if len(x) > 2 else x


def rainflow(x):
    """Returns list of (range, count) with count 0.5 or 1."""
    stack, out = [], []
    for v in _reversals(x):
        stack.append(v)
        while len(stack) >= 3:
            X = abs(stack[-1] - stack[-2])
            Y = abs(stack[-2] - stack[-3])
            if X < Y:
                break
            if len(stack) == 3:
                out.append((Y, 0.5))
                stack.pop(0)
            else:
                out.append((Y, 1.0))
                last = stack.pop()
                stack.pop(); stack.pop()
                stack.append(last)
    for i in range(len(stack) - 1):
        out.append((abs(stack[i + 1] - stack[i]), 0.5))
    return out


def del_equivalent(x, m, T, f_eq=1.0):
    """Damage-equivalent load range at frequency f_eq over duration T (Woehler slope m)."""
    cyc = rainflow(x)
    if not cyc:
        return 0.0
    rng = np.array([c[0] for c in cyc]); n = np.array([c[1] for c in cyc])
    return float((np.sum(n * rng ** m) / (f_eq * T)) ** (1.0 / m))
