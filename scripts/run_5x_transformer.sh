#!/usr/bin/env bash
# 5 sequential identical training runs (seed=42) to measure run-to-run variance.
set -u
cd "$(dirname "$0")/.."
PY=/home/malashenko_sa/.conda/envs/work/bin/python
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8

for i in 1 2 3 4 5; do
  log="outputs/night_logs/transformer_rep${i}_$(date +%Y%m%d_%H%M%S).log"
  echo "=== run $i/5 -> $log ==="
  "$PY" tts_transformer_train.py > "$log" 2>&1
  echo "=== run $i/5 finished, exit=$? ==="
done
echo "ALL RUNS DONE"
