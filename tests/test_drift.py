import random

import pytest

from lyapmon.drift import DriftConfig, DriftDetector, DriftState, Status


def make_detector(**kwargs):
    det = DriftDetector(DriftConfig(**kwargs))
    rng = random.Random(0)
    det.calibrate([rng.gauss(0, 0.1) for _ in range(20)])
    return det


def test_stays_stable_under_zero_mean_noise():
    det = make_detector()
    rng = random.Random(1)
    statuses = [det.update(rng.gauss(0, 0.1)).status for _ in range(200)]
    assert Status.UNSTABLE not in statuses


def test_fires_on_sustained_positive_drift():
    det = make_detector(consecutive=3)
    rng = random.Random(2)
    fired_at = None
    for k in range(50):
        res = det.update(0.3 + rng.gauss(0, 0.1))
        if res.status == Status.UNSTABLE:
            fired_at = k
            break
    assert fired_at is not None and fired_at < 10


def test_negative_drift_is_stable():
    det = make_detector()
    res = None
    for _ in range(30):
        res = det.update(-0.2)
    assert res.status == Status.STABLE
    assert res.drift_estimate < 0


def test_page_hinkley_catches_slow_drift_under_ewma_threshold():
    # Drift small relative to the calibrated noise but relentless: the EWMA
    # threshold z*sigma_ewma may sit above it, Page-Hinkley accumulates.
    det = DriftDetector(DriftConfig(z_threshold=10.0, ph_lambda=8.0))
    det.calibrate([0.05, -0.05, 0.04, -0.04, 0.05, -0.05])
    assert det.threshold > 0.04  # the drift below stays under the EWMA gate
    fired = []
    for _ in range(400):
        res = det.update(0.04)
        fired = res.detectors_fired
        if fired:
            break
    assert "page_hinkley" in fired


def test_consecutive_requirement_filters_single_spike():
    det = make_detector(consecutive=3)
    res = det.update(5.0)  # one huge spike
    assert res.status == Status.WARNING
    res = det.update(-1.0)
    assert res.breaches == 0


def test_state_roundtrip_preserves_behaviour():
    det1 = make_detector()
    for x in [0.2, 0.25, 0.3]:
        det1.update(x)
    det2 = DriftDetector(det1.config, DriftState.from_dict(det1.state.to_dict()))
    r1 = det1.update(0.35)
    r2 = det2.update(0.35)
    assert r1.status == r2.status
    assert r1.drift_estimate == pytest.approx(r2.drift_estimate)


def test_reset_alarm_clears_accumulators():
    det = make_detector(consecutive=1)
    for _ in range(10):
        det.update(1.0)
    det.reset_alarm()
    assert det.state.breaches == 0
    assert det.update(0.0).status != Status.UNSTABLE


def test_config_validation():
    with pytest.raises(ValueError):
        DriftConfig(ewma_lambda=0)
    with pytest.raises(ValueError):
        DriftConfig(consecutive=0)
