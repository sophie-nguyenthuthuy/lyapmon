import numpy as np
import pytest

from lyapmon import (
    DriftConfig,
    JSONLStore,
    LyapunovMonitor,
    Status,
)

FEATURES = ["loss", "psi"]


def healthy_metrics(rng):
    return {"loss": rng.normal(1.0, 0.05), "psi": abs(rng.normal(0.02, 0.01))}


def test_warmup_then_stable_under_healthy_loop():
    rng = np.random.default_rng(0)
    mon = LyapunovMonitor(FEATURES, warmup=8)
    verdicts = [mon.observe(healthy_metrics(rng), str(i)) for i in range(40)]
    assert all(v.status == Status.WARMING_UP for v in verdicts[:8])
    assert all(v.status != Status.UNSTABLE for v in verdicts)
    assert any(v.status == Status.STABLE for v in verdicts[8:])


def test_detects_diverging_loop():
    rng = np.random.default_rng(1)
    mon = LyapunovMonitor(FEATURES, warmup=8)
    status_seq = []
    for i in range(60):
        m = healthy_metrics(rng)
        if i >= 15:  # loss starts compounding 10%/cycle
            m["loss"] *= 1.1 ** (i - 15)
        status_seq.append(mon.observe(m, str(i)).status)
    assert Status.UNSTABLE in status_seq
    assert status_seq.index(Status.UNSTABLE) >= 15


def test_persistence_across_processes(tmp_path):
    """A fresh monitor instance per cycle (the Airflow situation) behaves
    identically to one long-lived instance."""
    rng1 = np.random.default_rng(2)
    rng2 = np.random.default_rng(2)
    path = tmp_path / "hist.jsonl"

    long_lived = LyapunovMonitor(FEATURES, warmup=6)
    verdicts_a = [long_lived.observe(healthy_metrics(rng1), str(i)) for i in range(30)]

    verdicts_b = []
    for i in range(30):
        fresh = LyapunovMonitor(FEATURES, warmup=6, store=JSONLStore(path))
        verdicts_b.append(fresh.observe(healthy_metrics(rng2), str(i)))

    for a, b in zip(verdicts_a, verdicts_b, strict=True):
        assert a.status == b.status
        assert a.V == pytest.approx(b.V)
        assert a.drift_estimate == pytest.approx(b.drift_estimate)


def test_checkpoint_feature_mismatch_is_rejected(tmp_path):
    path = tmp_path / "hist.jsonl"
    mon = LyapunovMonitor(FEATURES, warmup=6, store=JSONLStore(path))
    for i in range(4):
        mon.observe({"loss": 1.0 + 0.01 * i, "psi": 0.02}, str(i))
    with pytest.raises(ValueError, match="features"):
        LyapunovMonitor(["other"], warmup=6, store=JSONLStore(path))


def test_rebaseline_reenters_warmup():
    rng = np.random.default_rng(3)
    mon = LyapunovMonitor(FEATURES, warmup=6)
    for i in range(10):
        mon.observe(healthy_metrics(rng), str(i))
    assert not mon.in_warmup
    mon.rebaseline()
    assert mon.in_warmup
    v = mon.observe(healthy_metrics(rng), "post")
    assert v.status == Status.WARMING_UP


def test_alerters_receive_verdicts():
    rng = np.random.default_rng(4)
    seen = []
    mon = LyapunovMonitor(FEATURES, warmup=6, alerters=[seen.append])
    for i in range(7):
        mon.observe(healthy_metrics(rng), str(i))
    assert len(seen) == 7


def test_top_contributors_identify_moving_feature():
    rng = np.random.default_rng(5)
    mon = LyapunovMonitor(FEATURES, warmup=8, drift_config=DriftConfig(consecutive=2))
    last = None
    for i in range(25):
        m = healthy_metrics(rng)
        if i >= 12:
            m["psi"] += 0.05 * (i - 11)  # psi is the culprit
        last = mon.observe(m, str(i))
    assert last.top_contributors
    assert last.top_contributors[0][0] == "psi"


def test_external_lyapunov_fn():
    from lyapmon import CallableV

    mon = LyapunovMonitor(
        ["x"], warmup=6, lyapunov_fn=CallableV(lambda v: float(v[0] ** 2))
    )
    first = mon.observe({"x": 1.0}, "0")
    assert first.status == Status.WARMING_UP  # establishes V_0
    second = mon.observe({"x": 1.0}, "1")
    assert second.V == pytest.approx(1.0)
    assert second.delta_V == pytest.approx(0.0)
