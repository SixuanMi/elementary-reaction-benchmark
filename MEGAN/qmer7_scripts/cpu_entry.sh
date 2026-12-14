#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RUN_DIR="${RUN_DIR:-$SCRIPT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PROJECT_ROOT="$REPO_ROOT"
export QMER_CACHE_CONFIG="${QMER_CACHE_CONFIG:-$REPO_ROOT/checkpoints/vocab/qmer_cache_config.json}"
export DATA_DIR="${DATA_DIR:-$RUN_DIR/data}"
export LOGS_DIR="${LOGS_DIR:-$RUN_DIR/logs}"
export PYTHONPATH="$SCRIPT_DIR:$REPO_ROOT:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 N_JOBS=1 CUDA_VISIBLE_DEVICES=""
exec "$PYTHON_BIN" "$SCRIPT_DIR/prepare_cache.py"
