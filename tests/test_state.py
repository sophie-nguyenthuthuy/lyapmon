import numpy as np
import pytest

from lyapmon.state import StateVector, ks_distance, mean_shift, psi, rate_shift, weight_delta_norm


def test_state_vector_order_and_values():
    x = StateVector(["b", "a"], {"a": 1.0, "b": 2.0})
    assert x.features == ("b", "a")
    assert x.values.tolist() == [2.0, 1.0]
    assert x.as_dict() == {"b": 2.0, "a": 1.0}


def test_state_vector_rejects_missing_and_nonfinite():
    with pytest.raises(ValueError, match="missing"):
        StateVector(["a", "b"], {"a": 1.0})
    with pytest.raises(ValueError, match="non-finite"):
        StateVector(["a"], {"a": float("nan")})


def test_psi_zero_for_same_distribution_and_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    same = rng.normal(0, 1, 5000)
    shifted = rng.normal(1.0, 1, 5000)
    assert psi(ref, same) < 0.02
    assert psi(ref, shifted) > 0.25
    assert psi(ref, shifted) > psi(ref, same)


def test_ks_distance_bounds():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 2000)
    assert ks_distance(ref, ref) == pytest.approx(0.0, abs=1e-12)
    far = rng.normal(10, 1, 2000)
    assert ks_distance(ref, far) > 0.99


def test_mean_shift_in_sigma_units():
    rng = np.random.default_rng(2)
    ref = rng.normal(0, 2, 20000)
    act = rng.normal(2, 2, 20000)
    assert mean_shift(ref, act) == pytest.approx(1.0, abs=0.05)


def test_rate_shift_sign():
    assert rate_shift(0.5, 0.5) == pytest.approx(0.0)
    assert rate_shift(0.1, 0.3) > 0
    assert rate_shift(0.3, 0.1) < 0


def test_weight_delta_norm_relative():
    prev = np.array([3.0, 4.0])  # norm 5
    curr = np.array([3.0, 5.0])
    assert weight_delta_norm(prev, curr) == pytest.approx(1 / 5)
    assert weight_delta_norm(prev, curr, relative=False) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        weight_delta_norm(np.zeros(2), np.zeros(3))
