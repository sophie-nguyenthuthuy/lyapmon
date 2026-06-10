"""A minimal retraining loop with a data-feedback knob, for demos and tests.

The loop estimates the mean of an organic signal (truth = 0). Each cycle a
fraction ``feedback_gain`` of the new training batch is generated *by the
deployed model's own influence on data collection* (exposure bias), amplified
by ``amplification``:

    sample ~ (1 - g) * N(0, 1)  +  g * N(amplification * p_{k-1}, 1)
    p_k     = (1 - lr) * p_{k-1} + lr * mean(batch_k)

The closed-loop pole is a = 1 - lr + lr * g * amplification, so the loop is
stable iff g * amplification < 1: the critical feedback gain is
g_crit = 1 / amplification. The feedback switches on at cycle ``onset`` — a
regime change, like a ranking feature shipping — so the warmup window really
is healthy, the way a commissioned loop would be. Above the critical gain
the model's bias then compounds a few percent per cycle: a slow burn that
stays invisible to the eval (loss grows *quadratically* in the bias, and the
eval window is re-drawn each cycle like any latest-labeled-data eval) long
after distribution observables (linear in the bias) have started moving.
That gap is exactly the lead time a Lyapunov drift monitor buys you.

``run_simulation`` plays the loop against a LyapunovMonitor and against the
naive practice it replaces (eval-loss level threshold: warmup mean + 3 sigma,
2 consecutive cycles — the same rule as model-collapse-testbed) and reports
both detection times.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .drift import DriftConfig, Status
from .monitor import LyapunovMonitor
from .state import mean_shift, psi

FEATURES = ["eval_loss", "psi_train", "train_mean_shift", "weight_delta"]


@dataclass
class SimConfig:
    feedback_gain: float = 0.65
    amplification: float = 2.0
    learning_rate: float = 0.4
    batch_size: int = 400
    holdout_size: int = 2000
    cycles: int = 80
    warmup: int = 16
    onset: int = 20  # cycle at which the feedback path switches on
    # Cycles until outcome labels arrive: eval_loss at cycle k scores the
    # model from k - label_delay (both detectors see the same delayed eval;
    # the distribution observables are label-free and stay current).
    label_delay: int = 0
    seed: int = 7


@dataclass
class SimResult:
    config: SimConfig
    records: list[dict] = field(default_factory=list)
    lyapmon_detect: int | None = None  # cycle index of first UNSTABLE
    naive_detect: int | None = None  # cycle index of naive eval-loss alarm

    @property
    def lead_time(self) -> int | None:
        if self.lyapmon_detect is None or self.naive_detect is None:
            return None
        return self.naive_detect - self.lyapmon_detect


def run_simulation(
    config: SimConfig | None = None,
    monitor: LyapunovMonitor | None = None,
) -> SimResult:
    cfg = config or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    monitor = monitor or LyapunovMonitor(
        features=FEATURES,
        warmup=cfg.warmup,
        drift_config=DriftConfig(),
    )

    reference = rng.normal(0.0, 1.0, cfg.holdout_size)  # frozen at commissioning
    p_prev = 0.0
    p_history: list[float] = []
    result = SimResult(config=cfg)

    # Naive baseline detector state (the practice lyapmon is compared against)
    naive_window: list[float] = []
    naive_mu = naive_sigma = None
    naive_breaches = 0

    for k in range(cfg.cycles):
        gain = cfg.feedback_gain if k >= cfg.onset else 0.0
        n_feedback = rng.binomial(cfg.batch_size, gain)
        organic = rng.normal(0.0, 1.0, cfg.batch_size - n_feedback)
        influenced = rng.normal(cfg.amplification * p_prev, 1.0, n_feedback)
        batch = np.concatenate([organic, influenced])

        p_new = (1 - cfg.learning_rate) * p_prev + cfg.learning_rate * float(batch.mean())

        # Eval the way practitioners do: on the latest labeled window,
        # re-drawn each cycle (organic data, so the eval itself is honest).
        # With label_delay, the freshest fully-labeled cohort scores the
        # model that was live back then.
        p_history.append(p_new)
        p_evaluated = p_history[max(0, k - cfg.label_delay)]
        holdout = rng.normal(0.0, 1.0, cfg.holdout_size)
        metrics = {
            "eval_loss": float(np.mean((holdout - p_evaluated) ** 2)),
            "psi_train": psi(reference, batch),
            "train_mean_shift": mean_shift(reference, batch),
            "weight_delta": abs(p_new - p_prev),
        }
        p_prev = p_new

        verdict = monitor.observe(metrics, cycle_id=str(k))
        if verdict.status == Status.UNSTABLE and result.lyapmon_detect is None:
            result.lyapmon_detect = k

        # Naive rule: warmup-calibrated level threshold on eval loss alone.
        if k < cfg.warmup:
            naive_window.append(metrics["eval_loss"])
            if k == cfg.warmup - 1:
                arr = np.asarray(naive_window)
                naive_mu, naive_sigma = float(arr.mean()), float(arr.std(ddof=1))
        elif naive_mu is not None and result.naive_detect is None:
            if metrics["eval_loss"] > naive_mu + 3 * max(naive_sigma, 1e-12):
                naive_breaches += 1
                if naive_breaches >= 2:
                    result.naive_detect = k
            else:
                naive_breaches = 0

        result.records.append(
            {
                "cycle": k,
                "model_bias": p_new,
                **metrics,
                "V": verdict.V,
                "delta_V": verdict.delta_V,
                "drift": verdict.drift_estimate,
                "threshold": verdict.threshold,
                "status": verdict.status,
            }
        )

    return result
