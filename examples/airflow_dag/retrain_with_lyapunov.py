"""Demo retraining DAG with a Lyapunov stability gate.

Each DAG run is one retraining cycle of a model that partially trains on
data influenced by its own predictions (the loop from ``lyapmon.sim``).
Model state and monitor history persist under $LYAPMON_DEMO_DIR so cycles
chain across runs.

Demo script:
  1. Set Airflow Variable ``feedback_gain`` to 0.30 and trigger ~20 runs:
     every run green, gate STABLE, drift hugging zero.
  2. Flip ``feedback_gain`` to 0.65 (a "ranking feature ships").
  3. Keep triggering: distribution observables creep, drift turns positive,
     and the gate task fails — deploy blocked — while the eval task is
     still reporting a healthy loss.

If MLflow is reachable (MLFLOW_TRACKING_URI), each cycle is also logged as
a run with the lyapmon.* metrics next to the model metrics.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from airflow.decorators import dag, task
from airflow.models import Variable

from lyapmon import mean_shift, psi
from lyapmon.integrations.airflow import lyapunov_gate_callable

DEMO_DIR = Path(os.environ.get("LYAPMON_DEMO_DIR", "/tmp/lyapmon-demo"))
MODEL_STATE = DEMO_DIR / "model_state.json"
HISTORY = DEMO_DIR / "history.jsonl"
FEATURES = ["eval_loss", "psi_train", "train_mean_shift", "weight_delta"]

AMPLIFICATION = 2.0
LEARNING_RATE = 0.4
BATCH = 400


def _load_state() -> dict:
    if MODEL_STATE.exists():
        return json.loads(MODEL_STATE.read_text())
    return {"p": 0.0, "cycle": 0}


@dag(
    dag_id="retrain_with_lyapunov",
    start_date=datetime(2026, 1, 1),
    schedule=None,  # trigger manually (or via the demo loop script)
    catchup=False,
    tags=["lyapmon", "demo"],
)
def retrain_with_lyapunov():
    @task
    def ingest() -> dict:
        """Collect this cycle's training batch — partly model-influenced."""
        state = _load_state()
        gain = float(Variable.get("feedback_gain", default_var=0.3))
        rng = np.random.default_rng(state["cycle"])
        n_fb = rng.binomial(BATCH, gain)
        organic = rng.normal(0.0, 1.0, BATCH - n_fb)
        influenced = rng.normal(AMPLIFICATION * state["p"], 1.0, n_fb)
        batch = np.concatenate([organic, influenced])
        DEMO_DIR.mkdir(parents=True, exist_ok=True)
        return {"batch": batch.tolist(), "gain": gain}

    @task
    def train(ingested: dict) -> dict:
        state = _load_state()
        batch = np.asarray(ingested["batch"])
        p_new = (1 - LEARNING_RATE) * state["p"] + LEARNING_RATE * float(batch.mean())
        return {"p_prev": state["p"], "p_new": p_new, "cycle": state["cycle"]}

    @task
    def evaluate(ingested: dict, trained: dict) -> dict:
        """Compute the state vector lyapmon will watch."""
        rng = np.random.default_rng(10_000 + trained["cycle"])
        reference = rng.normal(0.0, 1.0, 2000)
        holdout = rng.normal(0.0, 1.0, 2000)
        batch = np.asarray(ingested["batch"])
        return {
            "eval_loss": float(np.mean((holdout - trained["p_new"]) ** 2)),
            "psi_train": psi(reference, batch),
            "train_mean_shift": mean_shift(reference, batch),
            "weight_delta": abs(trained["p_new"] - trained["p_prev"]),
        }

    @task
    def lyapunov_gate(metrics: dict, **context) -> dict:
        record = lyapunov_gate_callable(
            features=FEATURES,
            history_path=str(HISTORY),
            metrics=metrics,
            warmup=16,
            **context,
        )
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
        if tracking_uri:
            import mlflow

            from lyapmon.integrations.mlflow import log_verdict
            from lyapmon.monitor import Verdict

            mlflow.set_experiment("retrain_with_lyapunov")
            with mlflow.start_run(run_name=record["cycle_id"]):
                mlflow.log_metrics(metrics)
                log_verdict(Verdict(**{
                    k: record[k]
                    for k in (
                        "cycle_id", "status", "V", "delta_V",
                        "drift_estimate", "threshold",
                    )
                }))
        return record

    @task
    def deploy(trained: dict, gate_record: dict) -> None:
        """Only reached while the loop holds its stability evidence."""
        state = {"p": trained["p_new"], "cycle": trained["cycle"] + 1}
        MODEL_STATE.write_text(json.dumps(state))

    ingested = ingest()
    trained = train(ingested)
    metrics = evaluate(ingested, trained)
    gate_record = lyapunov_gate(metrics)
    deploy(trained, gate_record)


retrain_with_lyapunov()
