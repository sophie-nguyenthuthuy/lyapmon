# Conference demo: "Your retraining DAG is a control loop"

Target slot: 25–30 min talk + live demo (KCD / OpenInfra style).
Fallback at every step: the pure-CLI demo needs nothing but Python.

## Setup (before the talk)

```bash
docker compose -f demo/docker-compose.yml up -d
# wait for http://localhost:8080 (admin password: airflow logs) and :5001
chmod +x demo/run_cycles.sh
```

Pre-run 16 warmup cycles with `feedback_gain=0.3` so the audience doesn't
watch paint dry:

```bash
docker compose -f demo/docker-compose.yml exec airflow \
  airflow variables set feedback_gain 0.3
./demo/run_cycles.sh 16
```

## Talk skeleton

1. **The claim (2 min).** A retraining pipeline is not a batch job, it's a
   feedback system: the deployed model shapes tomorrow's training data.
   Exposure bias, label feedback, recursive training. Show the loop diagram.
2. **Why your dashboards miss it (3 min).** Eval loss on a holdout is
   quadratic in the model's bias and waits for labels; it's the last metric
   to move. Per-metric drift thresholds don't compose — ten yellow widgets,
   no verdict about *the loop*.
3. **Control theory has had this for 130 years (5 min).** Lyapunov: pick a
   positive function V of the system state that is zero at the good
   equilibrium; if every step decreases it on average, the system is stable.
   Foster's drift criterion gives the stochastic version. We don't certify —
   we *monitor the drift sign online*. One slide of math, no proofs.
4. **CLI demo (5 min).** `lyapmon simulate --feedback-gain 0.3` — drift
   hugs zero, all green. `--feedback-gain 0.65` — show the table: status
   flips at cycle ~34 while eval_loss still reads ~1.0; naive alarm 8 cycles
   later. Show demo.png. Mention `--label-delay 5` → lead widens to 12.
5. **Live Airflow demo (8 min).** The DAG is a real loop: ingest → train →
   evaluate → lyapunov_gate → deploy, state chained across runs.
   - Run 2–3 cycles green. Open the gate task log: V, ΔV, drift.
   - **Flip the knob on stage:** `airflow variables set feedback_gain 0.65`
     ("we shipped a ranking feature"). Run cycles with `./demo/run_cycles.sh 20`.
   - Watch the eval task stay green while the gate goes red:
     `LoopUnstableError: ... Deploy blocked`. The DAG graph view makes the
     point visually: deploy never ran.
   - Open MLflow: `lyapmon.drift` trend next to the flat eval metric.
6. **Bounded delegation (3 min).** The gate is the autonomy contract: the
   loop self-drives exactly while it can show contraction evidence, and the
   first sustained positive drift hands control back to a human. Same
   pattern generalizes to agent loops and any self-modifying system.
7. **Q&A landmines to prepare for:**
   - "Isn't this just drift detection?" — per-feature drift detectors give
     N independent thresholds on inputs; lyapmon gives one calibrated test
     on the *closed-loop trajectory*, plus contributor attribution.
   - "How do you choose V?" — default Mahalanobis works because near a
     healthy equilibrium any smooth V is locally quadratic; learned or
     certified candidates (lyacert) drop in as a callable.
   - "False alarm rate?" — threshold calibrated out-of-sample from warmup
     noise; seed-swept zero false alarms on stable AND near-critical loops
     in CI (`tests/test_sim.py`).
   - "What about intentional changes?" — `rebaseline()` re-enters warmup;
     that's a *governed* hand-back, which is the point.

## Reset between rehearsals

```bash
docker compose -f demo/docker-compose.yml exec airflow \
  bash -c 'rm -rf /opt/airflow/lyapmon-demo/*'
docker compose -f demo/docker-compose.yml exec airflow \
  airflow variables set feedback_gain 0.3
```
