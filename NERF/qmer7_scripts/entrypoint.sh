#!/bin/bash
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
case "$1" in 2025|2026|2027) ;; *) exit 2 ;; esac
export NERF_SEED="$1"
export NERF_RUN_DIR="${NERF_RUN_DIR:-$base/runs/seed_$1}"
mkdir -p "$NERF_RUN_DIR"
cd "$NERF_RUN_DIR"
exec >> console.log 2>&1
trap 'echo $? > exit_code.txt' EXIT
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
PY="${NERF_PYTHON:-python3}"
if [ ! -f "$NERF_RUN_DIR/TRAIN_COMPLETE.json" ]; then "$PY" "$base/train.py"; fi
if [ ! -f "$NERF_RUN_DIR/COMPLETE.json" ]; then "$PY" "$base/evaluate.py"; fi
