"""MLflow integration.

Two directions:

- ``log_verdict``: write V, Delta V, drift estimate and status into the
  active (or given) MLflow run, so the stability trace lives next to the
  model metrics it is judging.
- ``states_from_experiment``: rebuild the per-cycle state history from an
  experiment's finished runs — useful to backfill a monitor over an existing
  retraining history, or to replay an incident.

Requires ``pip install lyapmon[mlflow]``.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..monitor import Verdict

_STATUS_CODE = {"WARMING_UP": 0, "STABLE": 1, "WARNING": 2, "UNSTABLE": 3}


def _mlflow():
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover
        raise ImportError("mlflow is required: pip install 'lyapmon[mlflow]'") from exc
    return mlflow


def log_verdict(verdict: Verdict, run_id: str | None = None, prefix: str = "lyapmon") -> None:
    """Log a verdict's numbers and status into an MLflow run."""
    mlflow = _mlflow()
    metrics = {
        f"{prefix}.V": verdict.V,
        f"{prefix}.delta_V": verdict.delta_V,
        f"{prefix}.drift": verdict.drift_estimate,
        f"{prefix}.drift_threshold": verdict.threshold,
        f"{prefix}.status_code": float(_STATUS_CODE.get(verdict.status, -1)),
    }
    if run_id:
        client = mlflow.MlflowClient()
        for key, value in metrics.items():
            client.log_metric(run_id, key, value)
        client.set_tag(run_id, f"{prefix}.status", verdict.status)
    else:
        mlflow.log_metrics(metrics)
        mlflow.set_tag(f"{prefix}.status", verdict.status)


def states_from_experiment(
    experiment_name: str,
    metric_keys: Sequence[str],
    tracking_uri: str | None = None,
    max_runs: int = 1000,
) -> list[tuple[str, dict[str, float]]]:
    """Return ``[(run_id, {metric: value})]`` oldest-first for finished runs.

    Only runs that report *all* requested metrics are included, so the
    resulting list can be fed straight into ``LyapunovMonitor.observe``.
    """
    mlflow = _mlflow()
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError(f"MLflow experiment not found: {experiment_name}")
    runs = client.search_runs(
        [exp.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time ASC"],
        max_results=max_runs,
    )
    out: list[tuple[str, dict[str, float]]] = []
    for run in runs:
        metrics = run.data.metrics
        if all(k in metrics for k in metric_keys):
            out.append((run.info.run_id, {k: float(metrics[k]) for k in metric_keys}))
    return out
