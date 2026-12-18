"""Reference / disturbance profile helpers."""
from __future__ import annotations

import numpy as np


def pwl(t, points):
    """Piecewise-linear profile through (time, value) points; constant outside."""
    tp, vp = zip(*points)
    return np.interp(t, tp, vp)


def steps(t, v0, changes):
    """Piecewise-constant profile: changes = [(time, new_value), ...]."""
    out = np.full_like(t, float(v0))
    for tc, v in sorted(changes):
        out[t >= tc] = v
    return out


def ou(t, rng, tau, sigma, K=1):
    """Ornstein-Uhlenbeck (first-order filtered white) noise, stationary std
    ``sigma`` and correlation time ``tau``; shape (T, K)."""
    dt = t[1] - t[0]
    a = np.exp(-dt / tau)
    b = sigma * np.sqrt(1 - a * a)
    x = np.empty((len(t), K))
    x[0] = rng.normal(0, sigma, K)
    e = rng.normal(0, 1, (len(t), K))
    for i in range(1, len(t)):
        x[i] = a * x[i - 1] + b * e[i]
    return x


def sum_of_sines(t, rng, freqs, amps, K=1):
    """Random-phase sum of sinusoids (irregular sea state), shape (T, K)."""
    ph = rng.uniform(0, 2 * np.pi, (len(freqs), K))
    return np.einsum("f,tfk->tk", np.asarray(amps), np.sin(np.asarray(freqs)[None, :, None] * t[:, None, None] + ph[None]))


def jonswap(w, Hs, Tp, gamma=3.3):
    wp = 2 * np.pi / Tp
    sig = np.where(w <= wp, 0.07, 0.09)
    S_pm = (5 / 16) * Hs ** 2 * wp ** 4 / w ** 5 * np.exp(-1.25 * (wp / w) ** 4)
    A = 1 - 0.287 * np.log(gamma)
    return A * S_pm * gamma ** np.exp(-((w - wp) ** 2) / (2 * sig ** 2 * wp ** 2))


def kaimal(t, rng, V, sigma, K=1, L=340.2, rotor_D=None):
    """Longitudinal turbulence (IEC 61400-1 Kaimal spectrum, integral scale
    L = 8.1*Lambda_1), zero mean, std ``sigma``, shape (T, K), FFT synthesis
    with random phases. If ``rotor_D`` is given, a first-order rotor-averaging
    filter (corner V/(pi*D)) approximates the rotor-effective wind speed; the
    resulting signal is rescaled so that the hub-point variance is NOT kept
    (rotor-effective std < sigma, as in reality)."""
    n = len(t)
    dt = t[1] - t[0]
    f = np.fft.rfftfreq(n, dt)[1:]
    S = 4 * sigma ** 2 * L / V / (1 + 6 * f * L / V) ** (5 / 3)
    if rotor_D:
        S = S / (1 + (np.pi * f * rotor_D / V) ** 2)
    df = 1.0 / (n * dt)
    amp = np.sqrt(S * df / 2) * n
    ph = rng.uniform(0, 2 * np.pi, (len(f), K))
    spec = np.zeros((len(f) + 1, K), complex)
    spec[1:] = amp[:, None] * np.exp(1j * ph)
    return np.fft.irfft(spec, n=n, axis=0)


def jittered_bins(w0, w1, n, rng):
    """n frequency bins on [w0, w1] with random jitter (avoids periodicity)."""
    edges = np.linspace(w0, w1, n + 1)
    dw = edges[1] - edges[0]
    return edges[:-1] + rng.uniform(0, 1, n) * dw, dw
