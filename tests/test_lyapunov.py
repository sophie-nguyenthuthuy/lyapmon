import numpy as np
import pytest

from lyapmon.lyapunov import CallableV, MahalanobisV, QuadraticV
from lyapmon.state import StateVector


def sv(a, b):
    return StateVector(["a", "b"], {"a": a, "b": b})


def test_mahalanobis_zero_at_center_and_positive_away():
    rng = np.random.default_rng(0)
    warmup = [sv(rng.normal(1, 0.1), rng.normal(-2, 0.5)) for _ in range(50)]
    v = MahalanobisV().fit(warmup)
    at_center = StateVector(["a", "b"], dict(zip(["a", "b"], v.center, strict=True)))
    assert v(at_center) == pytest.approx(0.0, abs=1e-12)
    assert v(sv(2.0, -2.0)) > 0
    # one sigma in one component contributes ~1
    one_sigma = StateVector(["a", "b"], {"a": v.center[0] + v.sigma[0], "b": v.center[1]})
    assert v(one_sigma) == pytest.approx(1.0, abs=1e-9)


def test_mahalanobis_serialisation_roundtrip():
    rng = np.random.default_rng(1)
    warmup = [sv(rng.normal(), rng.normal()) for _ in range(10)]
    v = MahalanobisV().fit(warmup)
    v2 = MahalanobisV.from_dict(v.to_dict())
    probe = sv(0.7, -0.3)
    assert v2(probe) == pytest.approx(v(probe))


def test_mahalanobis_constant_component_does_not_explode():
    warmup = [sv(1.0, float(i)) for i in range(10)]
    v = MahalanobisV().fit(warmup)
    assert np.isfinite(v(sv(1.001, 5.0)))


def test_mahalanobis_unfitted_and_mismatch_errors():
    v = MahalanobisV()
    with pytest.raises(RuntimeError):
        v(sv(0, 0))
    v.fit([sv(0, 0), sv(1, 1), sv(2, 2)])
    with pytest.raises(ValueError, match="feature mismatch"):
        v(StateVector(["x", "y"], {"x": 0, "y": 0}))


def test_quadratic_v_requires_positive_definite():
    with pytest.raises(ValueError, match="positive definite"):
        QuadraticV([0, 0], [[1, 0], [0, -1]])
    v = QuadraticV([0, 0], [[2, 0], [0, 1]])
    assert v(sv(1, 1)) == pytest.approx(3.0)


def test_callable_v():
    v = CallableV(lambda vals: float(np.abs(vals).sum()))
    assert v(sv(-1, 2)) == pytest.approx(3.0)
