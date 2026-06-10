"""Prometheus integration.

Retraining cycles are batch events, so the natural patterns are:

- ``write_textfile``: drop a ``.prom`` file for node_exporter's textfile
  collector (zero extra dependencies), or
- ``push_to_gateway_``: push to a Pushgateway via prometheus-client
  (``pip install lyapmon[prometheus]``).

Exported series:

    lyapmon_v                 current Lyapunov value V(x_k)
    lyapmon_delta_v           one-step increment
    lyapmon_drift             EWMA drift estimate (alert when > threshold)
    lyapmon_drift_threshold   calibrated alert threshold
    lyapmon_status            0 warming up / 1 stable / 2 warning / 3 unstable

Suggested alert rule:

    - alert: RetrainingLoopUnstable
      expr: lyapmon_status >= 3
      for: 0m
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from ..monitor import Verdict

_STATUS_CODE = {"WARMING_UP": 0, "STABLE": 1, "WARNING": 2, "UNSTABLE": 3}


def _series(verdict: Verdict, labels: dict[str, str] | None) -> list[tuple[str, float]]:
    return [
        ("lyapmon_v", verdict.V),
        ("lyapmon_delta_v", verdict.delta_V),
        ("lyapmon_drift", verdict.drift_estimate),
        ("lyapmon_drift_threshold", verdict.threshold),
        ("lyapmon_status", float(_STATUS_CODE.get(verdict.status, -1))),
    ]


def write_textfile(verdict: Verdict, path: str, labels: dict[str, str] | None = None) -> None:
    """Atomically write metrics in exposition format for the textfile collector."""
    label_str = ""
    if labels:
        inner = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
        label_str = "{" + inner + "}"
    lines = [f"{name}{label_str} {value}" for name, value in _series(verdict, labels)]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    os.replace(tmp, target)


def push_to_gateway_(
    verdict: Verdict,
    gateway: str,
    job: str = "lyapmon",
    labels: dict[str, str] | None = None,
) -> None:
    try:
        from prometheus_client import CollectorRegistry, Gauge, push_to_gateway
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "prometheus-client is required: pip install 'lyapmon[prometheus]'"
        ) from exc
    registry = CollectorRegistry()
    label_names = sorted(labels) if labels else []
    for name, value in _series(verdict, labels):
        gauge = Gauge(name, name, label_names, registry=registry)
        (gauge.labels(**labels) if labels else gauge).set(value)
    push_to_gateway(gateway, job=job, registry=registry)
