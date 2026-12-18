"""Array backend shim: the same plant/controller code runs on NumPy (CPU) or
PyTorch (CPU/CUDA). Only the operations used by the simulators are wrapped."""
from __future__ import annotations

import numpy as np


class Backend:
    def __init__(self, kind: str = "numpy", device: str = "cpu", dtype: str | None = None):
        self.kind = kind
        if kind == "torch":
            import torch

            self.m = torch
            self.device = torch.device(device)
            dt = dtype or "float64"  # float64 everywhere: identical precision on CPU and GPU workers
            self.dtype = {"float32": torch.float32, "float64": torch.float64}[dt]
            torch.set_grad_enabled(False)
        elif kind == "numpy":
            self.m = np
            self.device = None
            self.dtype = np.float64 if (dtype or "float64") == "float64" else np.float32
        else:
            raise ValueError(kind)

    # ------------------------------------------------------------------ basics
    @property
    def is_torch(self) -> bool:
        return self.kind == "torch"

    def __repr__(self):
        return f"Backend({self.kind}, {self.device}, {self.dtype})"

    def asarray(self, a):
        if self.is_torch:
            if isinstance(a, self.m.Tensor):
                return a.to(device=self.device, dtype=self.dtype)
            return self.m.as_tensor(np.asarray(a, dtype=np.float64), dtype=self.dtype, device=self.device)
        return np.asarray(a, dtype=self.dtype)

    def index(self, a):
        """Integer index array."""
        if self.is_torch:
            return self.m.as_tensor(np.asarray(a, dtype=np.int64), device=self.device)
        return np.asarray(a, dtype=np.int64)

    def zeros(self, shape):
        if self.is_torch:
            return self.m.zeros(shape, dtype=self.dtype, device=self.device)
        return np.zeros(shape, dtype=self.dtype)

    def ones(self, shape):
        if self.is_torch:
            return self.m.ones(shape, dtype=self.dtype, device=self.device)
        return np.ones(shape, dtype=self.dtype)

    def full(self, shape, val):
        if self.is_torch:
            shape = (shape,) if isinstance(shape, int) else tuple(shape)  # torch.full needs a tuple
            return self.m.full(shape, float(val), dtype=self.dtype, device=self.device)
        return np.full(shape, val, dtype=self.dtype)

    def bool_zeros(self, shape):
        if self.is_torch:
            return self.m.zeros(shape, dtype=self.m.bool, device=self.device)
        return np.zeros(shape, dtype=bool)

    def numpy(self, a):
        if self.is_torch and isinstance(a, self.m.Tensor):
            return a.detach().cpu().numpy().astype(np.float64) if a.dtype != self.m.bool else a.detach().cpu().numpy()
        return np.asarray(a)

    def copy(self, a):
        return a.clone() if self.is_torch else a.copy()

    def _t(self, x, like):
        """Make a scalar a tensor compatible with ``like`` (torch only)."""
        if self.is_torch and not isinstance(x, self.m.Tensor):
            return self.m.full_like(like, float(x))
        return x

    # -------------------------------------------------------------- elementwise
    def exp(self, a):
        return self.m.exp(a)

    def log(self, a):
        return self.m.log(a)

    def sqrt(self, a):
        return self.m.sqrt(a)

    def tanh(self, a):
        return self.m.tanh(a)

    def sin(self, a):
        return self.m.sin(a)

    def cos(self, a):
        return self.m.cos(a)

    def abs(self, a):
        return self.m.abs(a)

    def sign(self, a):
        return self.m.sign(a)

    def isfinite(self, a):
        return self.m.isfinite(a)

    def maximum(self, a, b):
        if self.is_torch:
            ta, tb = isinstance(a, self.m.Tensor), isinstance(b, self.m.Tensor)
            if ta and not tb:
                return self.m.clamp(a, min=float(b))
            if tb and not ta:
                return self.m.clamp(b, min=float(a))
            return self.m.maximum(a, b)
        return np.maximum(a, b)

    def minimum(self, a, b):
        if self.is_torch:
            ta, tb = isinstance(a, self.m.Tensor), isinstance(b, self.m.Tensor)
            if ta and not tb:
                return self.m.clamp(a, max=float(b))
            if tb and not ta:
                return self.m.clamp(b, max=float(a))
            return self.m.minimum(a, b)
        return np.minimum(a, b)

    def clip(self, a, lo, hi):
        return self.minimum(self.maximum(a, lo), hi)

    def where(self, cond, a, b):
        if self.is_torch:
            ref = a if isinstance(a, self.m.Tensor) else b if isinstance(b, self.m.Tensor) else None
            if ref is None:
                ref = self.m.zeros(cond.shape, dtype=self.dtype, device=self.device)
            return self.m.where(cond, self._t(a, ref), self._t(b, ref))
        return np.where(cond, a, b)

    def logical_or(self, a, b):
        return self.m.logical_or(a, b)

    def logical_and(self, a, b):
        return self.m.logical_and(a, b)

    def logical_not(self, a):
        return self.m.logical_not(a)

    # ----------------------------------------------------------------- reducers
    def sum(self, a, axis=None):
        if self.is_torch:
            return self.m.sum(a) if axis is None else self.m.sum(a, dim=axis)
        return np.sum(a, axis=axis)

    def any(self, a):
        return bool(self.m.any(a))

    def stack(self, seq, axis=0):
        if self.is_torch:
            return self.m.stack(list(seq), dim=axis)
        return np.stack(list(seq), axis=axis)

    def floor(self, a):
        return self.m.floor(a)

    def to_index(self, a):
        return a.long() if self.is_torch else np.asarray(a).astype(np.int64)

    def take_rows(self, mat, rows, cols):
        """mat[rows, cols] for integer index arrays (ring-buffer gather)."""
        return mat[rows, cols]


def make_backend(spec: str | None) -> Backend:
    """'numpy', 'torch', 'torch:cuda:0', 'torch:cpu' ..."""
    if spec is None or spec == "numpy":
        return Backend("numpy")
    if spec.startswith("torch"):
        parts = spec.split(":", 1)
        dev = parts[1] if len(parts) > 1 else "cpu"
        return Backend("torch", dev)
    raise ValueError(spec)
