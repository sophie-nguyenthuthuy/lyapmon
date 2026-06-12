"""Monitor a self-consuming retraining loop with a CERTIFIED envelope.

`certified_envelope_alpha70.json` was exported by the retraining-dynamics
sandbox: a neural Lyapunov candidate for a loop running at synthetic-data
fraction alpha = 0.70 (bistable: a healthy attractor coexisting with a
degraded one). Its level c was certified empirically, capped by an
interval-arithmetic verifier, and then *formally proven* (branch-and-
bound with mean-value bounds): V(x) <= c really does imply recovery to
the healthy state under the deterministic map.

This example replays the exporting system's own dynamics (inlined,
15 lines) at a realistic per-cycle sample size (n = 2000) and injects
two pool-corruption events:

  cycle 15  small kick  -> V stays under c: *provably* recoverable,
                           the envelope alerter stays quiet;
  cycle 45  large kick  -> V > c: no guarantee — and on this seed the
                           loop indeed drifts to the degraded attractor.

The drift detector reacts to the V *trend*; the certified envelope adds
the absolute verdict ("still provably recoverable?") that a trend
detector cannot give.

Run:  .venv/bin/python examples/certified_envelope.py
"""

import pathlib

import numpy as np

from lyapmon.integrations.certified_envelope import (CertifiedEnvelopeV,
                                                     breach_alerter)
from lyapmon.monitor import LyapunovMonitor

HERE = pathlib.Path(__file__).parent
ALPHA, N, KAPPA0, KAPPA, DELTA0, DELTA, TAU, ETA = \
    0.70, 2000.0, 0.02, 0.5, 0.01, 0.15, 0.25, 0.7


def step(q, m, v, rng):
    """The exporting loop's retraining cycle (see retraining-dynamics)."""
    m_hat = m + rng.normal(0.0, np.sqrt(v / N))
    v_hat = v * (1 - 1 / N) * np.exp(rng.normal(0.0, np.sqrt(2 / N)))
    fid = np.exp(-(m_hat**2 + (1 - v_hat) ** 2) / TAU)
    q = float(np.clip((1 - ETA) * q + ETA * fid, 0, 1))
    m_syn = m_hat + DELTA0 + DELTA * (1 - q)
    v_syn = v_hat * max(0.0, 1 - KAPPA0 - KAPPA * (1 - q))
    m = ALPHA * m_syn
    v = (1 - ALPHA) + ALPHA * v_syn + ALPHA * (1 - ALPHA) * m_syn**2
    return q, m, v


env = CertifiedEnvelopeV.from_json(HERE / "certified_envelope_alpha70.json")
print(f"certificate: {env.kind} V, formally verified level c = "
      f"{env.level:.4f}, features {env.features}")

breaches = []
monitor = LyapunovMonitor(features=list(env.features), lyapunov_fn=env,
                          alerters=[breach_alerter(env, breaches.append)])

rng = np.random.default_rng(6)
q, m, v = float(env.x_star[0]), float(env.x_star[1]), float(env.x_star[2])
print(f"\n{'cycle':>5} {'q':>6} {'V':>8} {'margin':>8}  status")
for k in range(90):
    if k == 15:
        m, v = m + 0.072, v - 0.06
        print(f"{'':>6} --- small kick (V stays under c: guaranteed) ---")
    if k == 45:
        m, v = m + 0.24, v - 0.20
        print(f"{'':>6} --- LARGE kick (V > c: no guarantee) ---")
    n_breach = len(breaches)
    verdict = monitor.observe({"q": q, "m": m, "v": v}, cycle_id=str(k))
    margin = env.level - verdict.V
    flag = "  <-- breach alert" if len(breaches) > n_breach else ""
    if k % 10 == 0 or k in (15, 16, 45, 46, 89) or flag:
        print(f"{k:>5} {q:>6.3f} {verdict.V:>8.4f} {margin:>+8.4f}  "
              f"{verdict.status}{flag}")
    q, m, v = step(q, m, v, rng)

print(f"\n{len(breaches)} envelope-breach alerts, all after the large "
      f"kick at cycle 45;\nfinal quality q = {q:.3f} — the loop settled "
      f"on the degraded attractor,\nexactly what 'outside the certified "
      f"envelope' warns about.")
