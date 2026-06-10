"""State-vector construction for a retraining loop.

The monitor watches a small vector x_k of per-cycle observables that together
describe where the closed loop (data -> train -> deploy -> data) currently
sits. Everything here is sample-only: computable by the pipeline about itself,
no oracle access to ground truth required.

Typical components:

- an eval metric on a *fixed* holdout (loss, AUC, NLL)
- input drift of this cycle's training batch vs. a frozen reference (PSI/KS)
- prediction-distribution shift of the deployed model on a probe set
- label/positive-rate shift in the incoming training data
- parameter movement between consecutive trained models

The helpers below compute the standard observables from raw arrays so a DAG
task can build the vector in a few lines.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

__all__ = [
    "StateVector",
    "psi",
    "ks_distance",
    "mean_shift",
    "rate_shift",
    "weight_delta_norm",
]


class StateVector:
    """An ordered, named, finite float vector.

    Feature order is fixed at construction from ``features`` so that vectors
    from different cycles are comparable component-wise.
    """

    def __init__(self, features: Sequence[str], values: Mapping[str, float]):
        if not features:
            raise ValueError("features must be non-empty")
        missing = [f for f in features if f not in values]
        if missing:
            raise ValueError(f"state vector missing features: {missing}")
        arr = np.asarray([float(values[f]) for f in features], dtype=float)
        if not np.all(np.isfinite(arr)):
            bad = [f for f, v in zip(features, arr, strict=True) if not np.isfinite(v)]
            raise ValueError(f"non-finite state components: {bad}")
        self.features = tuple(features)
        self.values = arr

    def as_dict(self) -> dict[str, float]:
        return {f: float(v) for f, v in zip(self.features, self.values, strict=True)}

    def __len__(self) -> int:
        return len(self.features)

    def __repr__(self) -> str:
        inner = ", ".join(f"{f}={v:.4g}" for f, v in zip(self.features, self.values, strict=True))
        return f"StateVector({inner})"


def _as_clean(a) -> np.ndarray:
    arr = np.asarray(a, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("array has no finite values")
    return arr


def psi(reference, actual, bins: int = 10) -> float:
    """Population Stability Index of ``actual`` vs. ``reference``.

    Bins are quantiles of the reference distribution; both histograms are
    Laplace-smoothed so empty bins do not produce infinities. Rule of thumb:
    < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift.
    """
    ref = _as_clean(reference)
    act = _as_clean(actual)
    edges = np.quantile(ref, np.linspace(0.0, 1.0, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    if len(edges) < 3:  # near-constant reference: fall back to mean comparison
        return float(abs(act.mean() - ref.mean()))
    ref_frac = (np.histogram(ref, edges)[0] + 1.0) / (ref.size + len(edges) - 1)
    act_frac = (np.histogram(act, edges)[0] + 1.0) / (act.size + len(edges) - 1)
    return float(np.sum((act_frac - ref_frac) * np.log(act_frac / ref_frac)))


def ks_distance(reference, actual) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (no SciPy dependency)."""
    ref = np.sort(_as_clean(reference))
    act = np.sort(_as_clean(actual))
    grid = np.concatenate([ref, act])
    cdf_ref = np.searchsorted(ref, grid, side="right") / ref.size
    cdf_act = np.searchsorted(act, grid, side="right") / act.size
    return float(np.max(np.abs(cdf_ref - cdf_act)))


def mean_shift(reference, actual) -> float:
    """Shift of the mean in units of the reference standard deviation."""
    ref = _as_clean(reference)
    act = _as_clean(actual)
    scale = ref.std()
    if scale == 0:
        scale = 1.0
    return float((act.mean() - ref.mean()) / scale)


def rate_shift(reference_rate: float, actual_rate: float) -> float:
    """Log-odds shift between two rates (label positive rate, trigger rate)."""
    def logit(p: float) -> float:
        p = min(max(p, 1e-6), 1 - 1e-6)
        return float(np.log(p / (1 - p)))

    return logit(actual_rate) - logit(reference_rate)


def weight_delta_norm(previous, current, relative: bool = True) -> float:
    """L2 distance between consecutive parameter vectors.

    With ``relative=True`` the distance is normalised by the previous norm,
    making the observable scale-free across model sizes.
    """
    prev = np.asarray(previous, dtype=float).ravel()
    curr = np.asarray(current, dtype=float).ravel()
    if prev.shape != curr.shape:
        raise ValueError(f"shape mismatch: {prev.shape} vs {curr.shape}")
    dist = float(np.linalg.norm(curr - prev))
    if relative:
        base = float(np.linalg.norm(prev))
        dist = dist / base if base > 0 else dist
    return dist
