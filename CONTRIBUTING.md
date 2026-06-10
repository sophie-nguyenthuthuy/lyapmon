# Contributing to lyapmon

Thanks for your interest! Issues and pull requests are welcome.

## Development setup

```bash
git clone https://github.com/sophie-nguyenthuthuy/lyapmon
cd lyapmon
uv venv .venv && uv pip install -e '.[dev,plot]'
.venv/bin/pytest          # 43 tests, < 1s
.venv/bin/ruff check src tests
```

The core package depends only on NumPy. Keep it that way: anything that
needs Airflow, MLflow, Prometheus, or matplotlib belongs in
`src/lyapmon/integrations/` behind an optional extra, imported lazily.

## What makes a good PR

- **Bug fixes** — include a failing test first.
- **New state helpers** (drift observables) — must be sample-only (no oracle
  access to ground truth) and come with a test against a known distribution.
- **New integrations** (Kubeflow, Dagster, Flyte, …) — mirror the Airflow
  gate: read metrics from the orchestrator's native channel, checkpoint
  through a `Store`, fail the task on `UNSTABLE`.
- **Detector changes** — anything touching the drift test must keep the
  seed-swept guarantee in `tests/test_sim.py`: zero false alarms on stable
  and near-critical loops, and an alarm with positive lead time over the
  naive eval-loss rule on divergent loops.

## Conventions

- `ruff check` clean (`E`, `F`, `I`, `UP`, `B`), line length 100.
- Python ≥ 3.10, type hints on public APIs.
- One logical change per PR; update `CHANGELOG.md` under an `Unreleased`
  heading.

## Questions / design discussions

Open a GitHub issue. For the certificate-side companion (CEGIS-learned,
dReal-verified candidates) see [lyacert](https://github.com/sophie-nguyenthuthuy/lyacert).
