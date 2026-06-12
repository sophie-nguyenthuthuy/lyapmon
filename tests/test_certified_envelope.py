"""Tests for the certified-envelope integration (no dependency on the
retraining-dynamics package: specs are built by hand)."""

import json

import numpy as np
import pytest

from lyapmon.integrations.certified_envelope import (CertifiedEnvelopeV,
                                                     breach_alerter)
from lyapmon.monitor import LyapunovMonitor
from lyapmon.state import StateVector

FEATURES = ["q", "m", "v"]
X_STAR = [0.95, 0.0, 0.9]


def quad_spec(level=0.1):
    return {"format": "retraining-dynamics-certificate-v1",
            "features": FEATURES, "level": level, "binding": "violation",
            "bounds": [[0, 1], [-0.6, 0.6], [0.05, 1.4]],
            "candidate": {"type": "quadratic", "x_star": X_STAR,
                          "P": np.eye(3).tolist()}}


def learned_spec(rng):
    h, k = 8, 4
    return {"format": "retraining-dynamics-certificate-v1",
            "features": FEATURES, "level": 0.5, "binding": "violation",
            "bounds": [[0, 1], [-0.6, 0.6], [0.05, 1.4]],
            "candidate": {"type": "learned", "x_star": X_STAR,
                          "scale": [0.5, 0.6, 0.675],
                          "W1": rng.normal(size=(h, 3)).tolist(),
                          "b1": rng.normal(size=h).tolist(),
                          "W2": rng.normal(size=(k, h)).tolist(),
                          "b2": rng.normal(size=k).tolist(),
                          "eps": 1e-3,
                          "P_anchor": (0.1 * np.eye(3)).tolist()}}


def test_quadratic_value_and_margin():
    env = CertifiedEnvelopeV(quad_spec())
    at_star = StateVector(FEATURES, dict(zip(FEATURES, X_STAR)))
    assert env(at_star) == 0.0
    assert env.inside(at_star) and env.margin(at_star) == env.level
    off = StateVector(FEATURES, {"q": 0.95, "m": 0.5, "v": 0.9})
    assert env(off) == pytest.approx(0.25)
    assert not env.inside(off)


def test_learned_matches_reference_formula():
    rng = np.random.default_rng(0)
    spec = learned_spec(rng)
    env = CertifiedEnvelopeV(spec)
    c = spec["candidate"]
    x = np.array([0.8, 0.2, 1.1])
    u = (x - np.array(c["x_star"])) / np.array(c["scale"])
    h = np.tanh(np.array(c["W1"]) @ u + np.array(c["b1"]))
    g = np.array(c["W2"]) @ h + np.array(c["b2"])
    g0 = np.array(c["W2"]) @ np.tanh(np.array(c["b1"])) + np.array(c["b2"])
    d = x - np.array(c["x_star"])
    expect = float((g - g0) @ (g - g0) + c["eps"] * (u @ u)
                   + d @ np.array(c["P_anchor"]) @ d)
    got = env(StateVector(FEATURES, dict(zip(FEATURES, x))))
    assert got == pytest.approx(expect)
    assert env.value(np.array(c["x_star"])) == 0.0   # PD by construction


def test_feature_mismatch_raises():
    env = CertifiedEnvelopeV(quad_spec())
    with pytest.raises(ValueError, match="feature mismatch"):
        env(StateVector(["a", "b", "c"], {"a": 0, "b": 0, "c": 0}))


def test_bad_format_rejected():
    spec = quad_spec()
    spec["format"] = "something-else"
    with pytest.raises(ValueError, match="unsupported certificate format"):
        CertifiedEnvelopeV(spec)


def test_from_json_roundtrip(tmp_path):
    p = tmp_path / "cert.json"
    p.write_text(json.dumps(quad_spec(level=0.2)))
    env = CertifiedEnvelopeV.from_json(p)
    assert env.level == 0.2 and env.kind == "quadratic"


def test_monitor_with_external_envelope_and_breach_alerter():
    env = CertifiedEnvelopeV(quad_spec(level=0.1))
    fired = []
    monitor = LyapunovMonitor(features=FEATURES, lyapunov_fn=env,
                              alerters=[breach_alerter(env, fired.append)])
    # healthy cycles near x*: the first live cycle just establishes V_0,
    # the second is a real verdict; no breach either way
    monitor.observe({"q": 0.95, "m": 0.01, "v": 0.9}, cycle_id="a")
    v = monitor.observe({"q": 0.95, "m": 0.02, "v": 0.91}, cycle_id="a2")
    assert v.status != "WARMING_UP"
    assert not fired
    # a state far outside the envelope must trip the absolute alerter
    monitor.observe({"q": 0.4, "m": 0.5, "v": 0.4}, cycle_id="b")
    assert fired and "outside the safe envelope" in fired[0]
