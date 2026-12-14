#!/bin/bash
set -euo pipefail
seed="$1"
base=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$(dirname "$(dirname "$base")")/audit_rdkit20260301_20261109/rdkit_runtime"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export WORKERS_PER_GPU=6
export SCORE_WORKERS=48
"${NERF_PYTHON:-python3}" "$base/run_single07_4gpu.py" "$seed"
