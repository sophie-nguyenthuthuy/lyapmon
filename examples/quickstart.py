"""Minimal library usage: wrap any retraining loop you already have.

Replace the body of `run_one_cycle` with your pipeline's real artifacts —
the point is that lyapmon only ever sees a dict of floats.

    python examples/quickstart.py
"""

import numpy as np

from lyapmon import JSONLStore, LogAlerter, LyapunovMonitor, mean_shift, psi, weight_delta_norm

rng = np.random.default_rng(0)
REFERENCE = rng.normal(0, 1, (5000, 4))  # frozen feature sample at commissioning
prev_weights = rng.normal(0, 1, 64)


def run_one_cycle(cycle: int) -> dict:
    """Stand-in for: ingest -> train -> evaluate."""
    global prev_weights
    batch = rng.normal(0.002 * cycle, 1, (2000, 4))  # mild creeping shift
    new_weights = prev_weights + rng.normal(0, 0.01, 64)
    metrics = {
        "eval_auc": float(np.clip(rng.normal(0.91, 0.005), 0, 1)),
        "psi_features": float(np.mean([psi(REFERENCE[:, j], batch[:, j]) for j in range(4)])),
        "pred_shift": mean_shift(REFERENCE[:, 0], batch[:, 0]),
        "weight_delta": weight_delta_norm(prev_weights, new_weights),
    }
    prev_weights = new_weights
    return metrics


monitor = LyapunovMonitor(
    features=["eval_auc", "psi_features", "pred_shift", "weight_delta"],
    warmup=20,
    store=JSONLStore("/tmp/lyapmon-quickstart/history.jsonl"),
    alerters=[LogAlerter()],
)

for cycle in range(60):
    verdict = monitor.observe(run_one_cycle(cycle), cycle_id=f"cycle-{cycle}")
    print(
        f"{verdict.cycle_id:>9}  {verdict.status:<10} "
        f"V={verdict.V:8.3f}  drift={verdict.drift_estimate:+8.4f}"
    )
    if verdict.unstable:
        print("contributors:", verdict.top_contributors)
        break
