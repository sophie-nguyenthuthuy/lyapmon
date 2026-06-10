#!/usr/bin/env bash
# Trigger N retraining cycles of the demo DAG, waiting for each to finish.
#   ./demo/run_cycles.sh 20
set -euo pipefail
N="${1:-10}"
for i in $(seq 1 "$N"); do
  echo "--- cycle $i/$N"
  docker compose -f "$(dirname "$0")/docker-compose.yml" exec airflow \
    airflow dags test retrain_with_lyapunov "2026-01-01T00:00:0$((i % 10))+00:00" \
    >/dev/null 2>&1 || { echo "GATE FAILED at cycle $i — loop unstable, deploy blocked"; exit 1; }
done
echo "all $N cycles green"
