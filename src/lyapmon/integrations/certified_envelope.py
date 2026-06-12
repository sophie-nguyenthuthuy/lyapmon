"""Certified safe-envelope candidates exported from `retraining-dynamics`.

The sandbox repo (github: retraining-dynamics) trains and *certifies*
Lyapunov candidates for a retraining loop: a sublevel set {V <= c} on
which the decrease condition is established by sampling + cross-entropy
search and then tightened by an interval-arithmetic verifier. Its
``save_certificate`` writes the candidate and its certified level to a
small JSON file; this module evaluates that file inside lyapmon with no
dependency on the sandbox package.

What the certificate adds over lyapmon's stock candidates: an absolute,
state-space meaning for V. ``MahalanobisV`` is a unitless distance — the
drift detector watches its *trend*. A certified envelope additionally
knows the level c below which convergence back to the commissioned-good
state is guaranteed (up to the certificate's resolution), so

    V(x) <= c        ->  inside the safe operating envelope
    margin = c - V   ->  how much guarantee is left

which turns the monitor's verdict from "drifting?" into "still provably
recoverable?". Use it as ``lyapunov_fn`` (skips warmup fitting — the
baseline is the certificate's x*) and add ``breach_alerter`` for the
absolute check:

    env = CertifiedEnvelopeV.from_json("certified_envelope_alpha70.json")
    monitor = LyapunovMonitor(features=env.features, lyapunov_fn=env,
                              alerters=[breach_alerter(env)])

The exporting loop's state must be mapped to the same features the
certificate was built on (default: q = eval fidelity in [0, 1],
m = mean offset, v = variance ratio of the training pool).
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Callable

import numpy as np

from ..monitor import Verdict
from ..state import StateVector

__all__ = ["CertifiedEnvelopeV", "breach_alerter"]

FORMAT = "retraining-dynamics-certificate-v1"


class CertifiedEnvelopeV:
    """Evaluate an exported certified Lyapunov candidate (quadratic or
    learned MLP form) as a lyapmon ``LyapunovFn``."""

    def __init__(self, spec: dict):
        if spec.get("format") != FORMAT:
            raise ValueError(f"unsupported certificate format: "
                             f"{spec.get('format')!r} (expected {FORMAT!r})")
        self.features = tuple(spec["features"])
        self.level = float(spec["level"])
        self.binding = spec.get("binding", "unknown")
        c = spec["candidate"]
        self.kind = c["type"]
        self.x_star = np.asarray(c["x_star"], dtype=float)
        if self.kind == "quadratic":
            self.P = np.asarray(c["P"], dtype=float)
        elif self.kind == "learned":
            self.scale = np.asarray(c["scale"], dtype=float)
            self.W1 = np.asarray(c["W1"], dtype=float)
            self.b1 = np.asarray(c["b1"], dtype=float)
            self.W2 = np.asarray(c["W2"], dtype=float)
            self.b2 = np.asarray(c["b2"], dtype=float)
            self.eps = float(c["eps"])
            self.P_anchor = (None if c.get("P_anchor") is None
                             else np.asarray(c["P_anchor"], dtype=float))
        else:
            raise ValueError(f"unknown candidate type {self.kind!r}")

    @classmethod
    def from_json(cls, path) -> "CertifiedEnvelopeV":
        return cls(json.loads(pathlib.Path(path).read_text()))

    # ------------------------------------------------------------- evaluate

    def value(self, values: np.ndarray) -> float:
        """V at a raw value vector (ordered like self.features)."""
        x = np.asarray(values, dtype=float)
        d = x - self.x_star
        if self.kind == "quadratic":
            return float(d @ self.P @ d)
        u = d / self.scale
        h = np.tanh(self.W1 @ u + self.b1)
        g = self.W2 @ h + self.b2
        g0 = self.W2 @ np.tanh(self.b1) + self.b2
        v = float((g - g0) @ (g - g0) + self.eps * (u @ u))
        if self.P_anchor is not None:
            v += float(d @ self.P_anchor @ d)
        return v

    def __call__(self, x: StateVector) -> float:
        if x.features != self.features:
            raise ValueError(f"feature mismatch: certificate was built on "
                             f"{self.features}, got {x.features}")
        return self.value(x.values)

    def margin(self, x: StateVector) -> float:
        """Certified level minus V: positive = inside the safe envelope."""
        return self.level - self(x)

    def inside(self, x: StateVector) -> bool:
        return self(x) <= self.level


def breach_alerter(envelope: CertifiedEnvelopeV,
                   sink: Callable[[str], None] = print
                   ) -> Callable[[Verdict], None]:
    """Alerter flagging cycles whose V exceeds the certified level —
    the loop has left the region where recovery is guaranteed, even if
    the drift detector has not fired yet (and vice versa: drift can fire
    on a trend that is still deep inside the envelope)."""

    def alert(verdict: Verdict) -> None:
        if verdict.V > envelope.level:
            sink(f"[certified-envelope] cycle {verdict.cycle_id}: "
                 f"V={verdict.V:.4f} > certified level "
                 f"{envelope.level:.4f} — outside the safe envelope "
                 f"(no recovery guarantee)")

    return alert
