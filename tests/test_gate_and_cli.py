"""The Airflow gate callable runs without Airflow installed (metrics passed
directly), and the CLI round-trips check/report against a history file."""

import json

import numpy as np
import pytest

from lyapmon.cli import main
from lyapmon.integrations.airflow import LoopUnstableError, lyapunov_gate_callable


def test_gate_passes_healthy_cycles_and_blocks_unstable(tmp_path):
    rng = np.random.default_rng(0)
    history = str(tmp_path / "gate.jsonl")

    def cycle(i, loss):
        return lyapunov_gate_callable(
            features=["loss", "psi"],
            history_path=history,
            metrics={"loss": loss, "psi": abs(rng.normal(0.02, 0.01))},
            warmup=6,
            run_id=f"run_{i}",
        )

    for i in range(12):  # healthy warmup + stable cycles
        record = cycle(i, rng.normal(1.0, 0.05))
        assert record["status"] in ("WARMING_UP", "STABLE", "WARNING")

    with pytest.raises(LoopUnstableError, match="Deploy blocked"):
        for i in range(12, 40):
            cycle(i, rng.normal(1.0, 0.05) * 1.15 ** (i - 12))


def test_gate_requires_some_metrics_source(tmp_path):
    with pytest.raises(ValueError, match="no metrics"):
        lyapunov_gate_callable(features=["a"], history_path=str(tmp_path / "h.jsonl"))


def test_cli_check_and_report(tmp_path, capsys):
    history = str(tmp_path / "cli.jsonl")
    for i in range(5):  # all warmup cycles (warmup=6)
        code = main(
            [
                "check",
                "--history",
                history,
                "--features",
                "loss,psi",
                "--metrics",
                json.dumps({"loss": 1.0 + 0.01 * i, "psi": 0.02 + 0.001 * i}),
                "--warmup",
                "6",
                "--cycle-id",
                str(i),
                "--fail-on-unstable",
            ]
        )
        assert code == 0
    out = capsys.readouterr().out
    assert '"status"' in out and '"WARMING_UP"' in out

    assert main(["report", "--history", history]) == 0
    report = capsys.readouterr().out
    assert "cycles:  5" in report


def test_cli_simulate_smoke(capsys):
    assert main(["simulate", "--cycles", "30", "--feedback-gain", "0.3"]) == 0
    out = capsys.readouterr().out
    assert "stable by construction" in out
