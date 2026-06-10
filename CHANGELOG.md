# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-06-10

Initial release.

### Added

- `LyapunovMonitor`: online drift test on a Lyapunov candidate `V(x)` —
  EWMA estimate of `E[ΔV]` with a warmup-calibrated threshold, plus a
  one-sided Page–Hinkley accumulator for slow drift. Verdicts
  `STABLE` / `WARNING` / `UNSTABLE` with top-contributor attribution.
- Lyapunov candidates: diagonal Mahalanobis (default, fitted on warmup),
  `QuadraticV`, and `CallableV` for learned/certified candidates.
- State helpers: `psi`, `ks_distance`, `mean_shift`, `rate_shift`,
  `weight_delta_norm` — all sample-only, no oracle access.
- `JSONLStore` checkpointing: a fresh monitor instance per DAG run behaves
  identically to a long-lived one.
- Integrations: Airflow gate (`lyapunov_gate_callable`, raises
  `LoopUnstableError` to block the deploy edge), MLflow logging/backfill,
  Prometheus textfile/Pushgateway export, webhook alerter.
- CLI: `lyapmon check`, `lyapmon report`, `lyapmon simulate` (closed-loop
  retraining simulation with exposure-bias feedback; instability is a knob —
  critical gain `g* = 1/κ`).
- Conference demo: Docker Compose stack (Airflow + MLflow), runnable DAG,
  talk track in `demo/DEMO.md`.

[0.1.0]: https://github.com/sophie-nguyenthuthuy/lyapmon/releases/tag/v0.1.0
