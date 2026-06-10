"""Airflow integration: the stability gate for a retraining DAG.

The intended wiring puts the gate between *evaluate* and *deploy*:

    ingest >> train >> evaluate >> lyapunov_gate >> deploy

While the loop's Lyapunov drift is negative the DAG runs fully autonomously.
The first sustained positive drift fails the gate task, which (a) blocks the
auto-deploy edge and (b) pages whoever watches the DAG — bounded delegation
expressed as one task.

``lyapunov_gate_callable`` works with the classic PythonOperator and with
TaskFlow on any Airflow >= 2.x; ``LyapunovGateOperator`` is sugar over it.

Requires Airflow only at DAG-parse time, not to import lyapmon itself.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence

from ..drift import DriftConfig
from ..monitor import LyapunovMonitor, Verdict
from ..store import JSONLStore

logger = logging.getLogger("lyapmon.airflow")


class LoopUnstableError(RuntimeError):
    """Raised by the gate when the retraining loop trends unstable."""


def lyapunov_gate_callable(
    features: Sequence[str],
    history_path: str,
    metrics: Mapping[str, float] | None = None,
    metrics_fn: Callable[..., Mapping[str, float]] | None = None,
    xcom_task_id: str | None = None,
    warmup: int = 10,
    drift_config: DriftConfig | None = None,
    alerters: Sequence[Callable[[Verdict], None]] = (),
    fail_on_unstable: bool = True,
    **context,
) -> dict:
    """Run one monitor cycle inside an Airflow task; returns the verdict record.

    Metrics resolution order: explicit ``metrics`` dict, then ``metrics_fn``
    (called with the Airflow context), then XCom pull of a dict pushed by
    ``xcom_task_id`` (typically the evaluate task).
    """
    if metrics is None and metrics_fn is not None:
        metrics = metrics_fn(**context)
    if metrics is None and xcom_task_id is not None:
        ti = context.get("ti") or context.get("task_instance")
        if ti is None:
            raise ValueError("xcom_task_id given but no task instance in context")
        metrics = ti.xcom_pull(task_ids=xcom_task_id)
    if metrics is None:
        raise ValueError("no metrics: pass metrics=, metrics_fn=, or xcom_task_id=")

    cycle_id = str(context.get("run_id") or context.get("ts") or "manual")
    monitor = LyapunovMonitor(
        features=features,
        warmup=warmup,
        drift_config=drift_config,
        store=JSONLStore(history_path),
        alerters=alerters,
    )
    verdict = monitor.observe(metrics, cycle_id=cycle_id)
    logger.info(
        "lyapmon gate: %s V=%.4f dV=%+.4f drift=%+.5f (thr %.5f)",
        verdict.status,
        verdict.V,
        verdict.delta_V,
        verdict.drift_estimate,
        verdict.threshold,
    )
    if fail_on_unstable and verdict.unstable:
        raise LoopUnstableError(
            f"Lyapunov drift positive for the retraining loop "
            f"(drift={verdict.drift_estimate:+.5f} > {verdict.threshold:.5f}, "
            f"detectors: {verdict.detectors_fired}). Deploy blocked; "
            f"inspect {history_path} and rebaseline after remediation."
        )
    return verdict.to_record()


def LyapunovGateOperator(task_id: str = "lyapunov_gate", **gate_kwargs):
    """Build a PythonOperator wrapping the gate. Import requires Airflow."""
    from airflow.operators.python import PythonOperator

    return PythonOperator(
        task_id=task_id,
        python_callable=lyapunov_gate_callable,
        op_kwargs=gate_kwargs,
    )
