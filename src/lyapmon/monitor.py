"""LyapunovMonitor: the one object a pipeline talks to.

Lifecycle per retraining cycle (e.g. as the last task of a DAG run):

    monitor = LyapunovMonitor(features=[...], store=JSONLStore(".../history.jsonl"))
    verdict = monitor.observe(metrics, cycle_id=run_id)
    if verdict.status == "UNSTABLE":
        ...block the deploy / page a human...

The monitor is stateless across processes: everything it needs (warmup
buffer, fitted baseline, detector state, previous V) is checkpointed in the
store and restored on construction.

Warmup semantics: the first ``warmup`` cycles are assumed healthy and are
used to (a) fit the baseline x*/sigma of V and (b) calibrate the Delta V
noise scale. During warmup the verdict status is WARMING_UP and no alerts
fire. Re-commission a loop after an intentional change with ``rebaseline()``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .drift import DriftConfig, DriftDetector, DriftState, Status
from .lyapunov import MahalanobisV
from .state import StateVector
from .store import InMemoryStore

__all__ = ["LyapunovMonitor", "Verdict", "Status"]


@dataclass
class Verdict:
    cycle_id: str
    status: str
    V: float
    delta_V: float
    drift_estimate: float
    threshold: float
    ph_score: float = 0.0
    ph_threshold: float = 0.0
    breaches: int = 0
    detectors_fired: list[str] = field(default_factory=list)
    top_contributors: list[tuple[str, float]] = field(default_factory=list)
    state: dict[str, float] = field(default_factory=dict)

    @property
    def unstable(self) -> bool:
        return self.status == Status.UNSTABLE

    def to_record(self) -> dict[str, Any]:
        return {
            "cycle_id": self.cycle_id,
            "status": self.status,
            "V": self.V,
            "delta_V": self.delta_V,
            "drift_estimate": self.drift_estimate,
            "threshold": self.threshold,
            "ph_score": self.ph_score,
            "ph_threshold": self.ph_threshold,
            "breaches": self.breaches,
            "detectors_fired": self.detectors_fired,
            "top_contributors": self.top_contributors,
            "state": self.state,
        }


class LyapunovMonitor:
    def __init__(
        self,
        features: Sequence[str],
        warmup: int = 10,
        drift_config: DriftConfig | None = None,
        store=None,
        alerters: Sequence[Callable[[Verdict], None]] = (),
        lyapunov_fn=None,
    ):
        if warmup < 6:
            raise ValueError(
                "warmup must be >= 6 cycles: half fits the baseline, half "
                "calibrates the drift noise out-of-sample (20+ recommended)"
            )
        self.features = tuple(features)
        self.warmup = warmup
        self.store = store if store is not None else InMemoryStore()
        self.alerters = list(alerters)
        self._external_v = lyapunov_fn
        self._v_fn = lyapunov_fn or MahalanobisV()
        self._detector = DriftDetector(drift_config)
        self._warmup_states: list[StateVector] = []
        self._prev_v: float | None = None
        self._cycle_count = 0
        self._restore()

    # ---------------------------------------------------------------- state

    @property
    def in_warmup(self) -> bool:
        return self._cycle_count < self.warmup

    def _restore(self) -> None:
        _, ckpt = self.store.load()
        if not ckpt:
            return
        if list(ckpt.get("features", [])) != list(self.features):
            raise ValueError(
                f"stored checkpoint features {ckpt.get('features')} do not match "
                f"monitor features {list(self.features)}; use a new store or rebaseline"
            )
        self._cycle_count = ckpt["cycle_count"]
        self._prev_v = ckpt["prev_v"]
        self._warmup_states = [
            StateVector(self.features, dict(zip(self.features, vals, strict=True)))
            for vals in ckpt.get("warmup_values", [])
        ]
        if ckpt.get("lyapunov") and self._external_v is None:
            self._v_fn = MahalanobisV.from_dict(ckpt["lyapunov"])
        self._detector = DriftDetector(
            self._detector.config, DriftState.from_dict(ckpt["detector"])
        )

    def _checkpoint(self) -> None:
        fitted = isinstance(self._v_fn, MahalanobisV) and self._v_fn.fitted
        self.store.save_checkpoint(
            {
                "features": list(self.features),
                "cycle_count": self._cycle_count,
                "prev_v": self._prev_v,
                "warmup_values": [s.values.tolist() for s in self._warmup_states],
                "lyapunov": self._v_fn.to_dict() if fitted else None,
                "detector": self._detector.state.to_dict(),
            }
        )

    def rebaseline(self) -> None:
        """Forget the baseline and re-enter warmup (after an intended change)."""
        self._warmup_states = []
        self._prev_v = None
        self._cycle_count = 0
        if self._external_v is None:
            self._v_fn = MahalanobisV()
        self._detector = DriftDetector(self._detector.config)
        self._checkpoint()

    def reset_alarm(self) -> None:
        self._detector.reset_alarm()
        self._checkpoint()

    # -------------------------------------------------------------- observe

    def observe(self, metrics: Mapping[str, float], cycle_id: str | None = None) -> Verdict:
        cycle_id = cycle_id if cycle_id is not None else str(self._cycle_count)
        x = StateVector(self.features, metrics)
        self._cycle_count += 1

        if self._external_v is None and not (
            isinstance(self._v_fn, MahalanobisV) and self._v_fn.fitted
        ):
            verdict = self._observe_warmup(x, cycle_id)
        else:
            verdict = self._observe_live(x, cycle_id)

        self.store.append(verdict.to_record())
        self._checkpoint()
        for alerter in self.alerters:
            alerter(verdict)
        return verdict

    def _observe_warmup(self, x: StateVector, cycle_id: str) -> Verdict:
        self._warmup_states.append(x)
        if len(self._warmup_states) >= self.warmup:
            self._fit_from_warmup()
        return Verdict(
            cycle_id=cycle_id,
            status=Status.WARMING_UP,
            V=0.0,
            delta_V=0.0,
            drift_estimate=0.0,
            threshold=0.0,
            state=x.as_dict(),
        )

    def _fit_from_warmup(self) -> None:
        # Split the warmup: fit the baseline on the first half, calibrate the
        # Delta V noise scale on the second half. In-sample calibration would
        # systematically underestimate live V noise (the baseline is fitted
        # to exactly those points), producing a threshold the healthy loop
        # breaches immediately.
        split = (len(self._warmup_states) + 1) // 2
        self._v_fn = MahalanobisV().fit(self._warmup_states[:split])
        vs = [self._v_fn(s) for s in self._warmup_states[split:]]
        delta_vs = [b - a for a, b in zip(vs, vs[1:], strict=False)]
        self._detector.calibrate(delta_vs)
        self._prev_v = vs[-1]
        self._warmup_states = []

    def _observe_live(self, x: StateVector, cycle_id: str) -> Verdict:
        v = self._v_fn(x)
        if self._prev_v is None:
            # External V supplied: first live cycle just establishes V_0.
            self._prev_v = v
            if self._detector.state.sigma_dv == 0.0:
                self._detector.state.sigma_dv = max(abs(v), 1.0) * 0.05
            return Verdict(
                cycle_id=cycle_id,
                status=Status.WARMING_UP,
                V=v,
                delta_V=0.0,
                drift_estimate=0.0,
                threshold=self._detector.threshold,
                state=x.as_dict(),
            )
        delta_v = v - self._prev_v
        self._prev_v = v
        result = self._detector.update(delta_v)
        return Verdict(
            cycle_id=cycle_id,
            status=result.status,
            V=v,
            delta_V=delta_v,
            drift_estimate=result.drift_estimate,
            threshold=result.threshold,
            ph_score=result.ph_score,
            ph_threshold=result.ph_threshold,
            breaches=result.breaches,
            detectors_fired=result.detectors_fired,
            top_contributors=self._contributors(x),
            state=x.as_dict(),
        )

    def _contributors(self, x: StateVector, top: int = 3) -> list[tuple[str, float]]:
        """Per-feature share of V — which observable is pushing the loop out."""
        if not isinstance(self._v_fn, MahalanobisV) or not self._v_fn.fitted:
            return []
        z2 = ((x.values - self._v_fn.center) / self._v_fn.sigma) ** 2
        total = float(z2.sum())
        if total <= 0:
            return []
        ranked = sorted(zip(self.features, z2 / total, strict=True), key=lambda t: -t[1])
        return [(name, round(float(share), 4)) for name, share in ranked[:top]]
