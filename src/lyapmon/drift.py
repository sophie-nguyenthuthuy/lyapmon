"""Online drift test on the Lyapunov increments.

Foster-Lyapunov intuition: a stochastic loop is stable when the expected
one-step drift of V is negative outside a small neighbourhood of the
equilibrium,

    E[ Delta V_k | x_k ] = E[ V(x_{k+1}) - V(x_k) | x_k ] <= -eps.

A single Delta V_k is noisy, so the monitor estimates the conditional drift
with an exponentially weighted moving average

    D_k = (1 - lam) * D_{k-1} + lam * Delta V_k

and raises UNSTABLE when D_k stays above a calibrated threshold for
``consecutive`` cycles. The threshold is theta = z * sigma_D, where sigma_D
is the standard deviation the EWMA would have under the warmup-estimated
Delta V noise (sigma_dv * sqrt(lam / (2 - lam))) — i.e. "drift positive
beyond what healthy-loop noise explains".

A Page-Hinkley accumulator over Delta V runs alongside as a second opinion:
it catches slow, sustained positive drift that stays under the EWMA
threshold. Either detector firing yields UNSTABLE.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = ["DriftConfig", "DriftState", "DriftDetector", "Status"]


class Status:
    WARMING_UP = "WARMING_UP"
    STABLE = "STABLE"
    WARNING = "WARNING"
    UNSTABLE = "UNSTABLE"


@dataclass
class DriftConfig:
    # Defaults tuned on the bundled feedback-loop simulation: zero false
    # alarms on stable and near-critical loops over a seed sweep, best lead
    # time on diverging ones (see tests/test_sim.py).
    ewma_lambda: float = 0.15
    z_threshold: float = 2.0
    consecutive: int = 2
    # Page-Hinkley: alarm when the cumulative excess of Delta V over an
    # allowance of ph_delta_sigma * sigma_dv exceeds ph_lambda * sigma_dv.
    # The allowance keeps zero-mean noise (a random walk in the accumulator)
    # from false-alarming; increments are winsorized at ph_clip_sigma so a
    # single outlier cycle cannot fire the cumulative detector by itself.
    ph_delta_sigma: float = 0.5
    ph_lambda: float = 8.0
    ph_clip_sigma: float = 5.0

    def __post_init__(self):
        if not 0 < self.ewma_lambda <= 1:
            raise ValueError("ewma_lambda must be in (0, 1]")
        if self.consecutive < 1:
            raise ValueError("consecutive must be >= 1")


@dataclass
class DriftState:
    """Serialisable detector state, persisted between pipeline cycles."""

    drift_ewma: float = 0.0
    sigma_dv: float = 0.0
    breaches: int = 0
    ph_sum: float = 0.0
    ph_min: float = 0.0
    cycles: int = 0
    fields_version: int = 1

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d: dict) -> DriftState:
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class DriftResult:
    status: str
    drift_estimate: float
    threshold: float
    breaches: int
    ph_score: float
    ph_threshold: float
    detectors_fired: list[str] = field(default_factory=list)


class DriftDetector:
    """Stateful detector over a stream of Delta V values."""

    def __init__(self, config: DriftConfig | None = None, state: DriftState | None = None):
        self.config = config or DriftConfig()
        self.state = state or DriftState()

    def calibrate(self, warmup_delta_vs: list[float]) -> None:
        """Set the noise scale from Delta V observed during a healthy warmup."""
        if len(warmup_delta_vs) < 2:
            raise ValueError("need at least 2 warmup Delta V samples")
        n = len(warmup_delta_vs)
        mean = sum(warmup_delta_vs) / n
        var = sum((d - mean) ** 2 for d in warmup_delta_vs) / (n - 1)
        self.state.sigma_dv = max(math.sqrt(var), 1e-12)

    @property
    def threshold(self) -> float:
        lam = self.config.ewma_lambda
        sigma_ewma = self.state.sigma_dv * math.sqrt(lam / (2.0 - lam))
        return self.config.z_threshold * sigma_ewma

    @property
    def ph_threshold(self) -> float:
        return self.config.ph_lambda * self.state.sigma_dv

    def update(self, delta_v: float) -> DriftResult:
        cfg, st = self.config, self.state
        st.cycles += 1

        # Winsorize the increment: a single outlier cycle (one bad batch)
        # must not be able to satisfy the consecutive-breach requirement on
        # its own via EWMA carry-over, nor fire the cumulative detector.
        # Sustained drift saturates at the clip every cycle and still fires.
        clip = cfg.ph_clip_sigma * st.sigma_dv
        dv_clipped = max(-clip, min(clip, delta_v)) if st.sigma_dv > 0 else delta_v

        st.drift_ewma = (1 - cfg.ewma_lambda) * st.drift_ewma + cfg.ewma_lambda * dv_clipped

        # Page-Hinkley (one-sided, increase detection)
        st.ph_sum += dv_clipped - cfg.ph_delta_sigma * st.sigma_dv
        st.ph_min = min(st.ph_min, st.ph_sum)
        ph_score = st.ph_sum - st.ph_min

        fired = []
        if st.drift_ewma > self.threshold:
            st.breaches += 1
            if st.breaches >= cfg.consecutive:
                fired.append("ewma")
        else:
            st.breaches = 0
        if ph_score > self.ph_threshold:
            fired.append("page_hinkley")

        if fired:
            status = Status.UNSTABLE
        elif st.breaches > 0 or st.drift_ewma > 0:
            status = Status.WARNING
        else:
            status = Status.STABLE

        return DriftResult(
            status=status,
            drift_estimate=st.drift_ewma,
            threshold=self.threshold,
            breaches=st.breaches,
            ph_score=ph_score,
            ph_threshold=self.ph_threshold,
            detectors_fired=fired,
        )

    def reset_alarm(self) -> None:
        """Acknowledge an alarm: clear the accumulators, keep calibration."""
        self.state.breaches = 0
        self.state.ph_sum = 0.0
        self.state.ph_min = 0.0
        self.state.drift_ewma = min(self.state.drift_ewma, 0.0)
