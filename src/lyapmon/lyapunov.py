"""Lyapunov candidate functions V(x) over the loop state vector.

The default is a diagonal Mahalanobis distance to a frozen baseline:

    V(x) = sum_i ((x_i - x*_i) / sigma_i)^2

where x* and sigma are estimated over a warmup window during which the loop
is assumed healthy (the "commissioned-good" state — same role as the
gens-0..5 baseline in model-collapse-testbed). V is positive definite around
x* and unitless, so components with different scales contribute comparably.

The interface is a plain callable returning a float, so a learned or
certified candidate (e.g. a lyacert-trained network exported as a function)
can be dropped in unchanged.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .state import StateVector

__all__ = ["LyapunovFn", "MahalanobisV", "QuadraticV", "CallableV"]

LyapunovFn = Callable[[StateVector], float]


class MahalanobisV:
    """Diagonal Mahalanobis V around a baseline fitted from warmup samples."""

    def __init__(self, min_sigma: float = 1e-6):
        self.min_sigma = min_sigma
        self.center: np.ndarray | None = None
        self.sigma: np.ndarray | None = None
        self.features: tuple[str, ...] | None = None

    @property
    def fitted(self) -> bool:
        return self.center is not None

    def fit(self, warmup: list[StateVector]) -> MahalanobisV:
        if len(warmup) < 2:
            raise ValueError("need at least 2 warmup samples to fit a baseline")
        self.features = warmup[0].features
        stacked = np.stack([s.values for s in warmup])
        self.center = stacked.mean(axis=0)
        # ddof=1 sample std; floor sigma so a constant warmup component does
        # not blow V up on the first real fluctuation.
        sigma = stacked.std(axis=0, ddof=1)
        floor = np.maximum(self.min_sigma, 1e-3 * np.abs(self.center))
        self.sigma = np.maximum(sigma, floor)
        return self

    def __call__(self, x: StateVector) -> float:
        if self.center is None or self.sigma is None:
            raise RuntimeError("MahalanobisV is not fitted; call fit() first")
        if x.features != self.features:
            raise ValueError(f"feature mismatch: {x.features} vs {self.features}")
        z = (x.values - self.center) / self.sigma
        return float(z @ z)

    def to_dict(self) -> dict:
        if self.center is None or self.sigma is None or self.features is None:
            raise RuntimeError("MahalanobisV is not fitted")
        return {
            "type": "mahalanobis",
            "features": list(self.features),
            "center": self.center.tolist(),
            "sigma": self.sigma.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> MahalanobisV:
        v = cls()
        v.features = tuple(d["features"])
        v.center = np.asarray(d["center"], dtype=float)
        v.sigma = np.asarray(d["sigma"], dtype=float)
        return v


class QuadraticV:
    """Full quadratic form V(x) = (x - x*)^T P (x - x*) with user-supplied P.

    Use when you have a P from theory or from solving a discrete Lyapunov
    equation for a locally identified linear model of the loop.
    """

    def __init__(self, center, P):
        self.center = np.asarray(center, dtype=float)
        self.P = np.asarray(P, dtype=float)
        if self.P.shape != (self.center.size, self.center.size):
            raise ValueError("P must be square and match the center dimension")
        eig = np.linalg.eigvalsh((self.P + self.P.T) / 2)
        if eig.min() <= 0:
            raise ValueError("P must be positive definite")

    def __call__(self, x: StateVector) -> float:
        d = x.values - self.center
        return float(d @ self.P @ d)


class CallableV:
    """Wrap an arbitrary ``f(values: np.ndarray) -> float`` as a Lyapunov fn."""

    def __init__(self, fn: Callable[[np.ndarray], float]):
        self.fn = fn

    def __call__(self, x: StateVector) -> float:
        return float(self.fn(x.values))
