#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
RUN="${RUN_DIR:-$ROOT/runs/full_seed${SEED:-2025}}"
ORIGIN_MT_PYTHON="${ORIGIN_MT_PYTHON:-python}"
SEED="${SEED:-2025}"
mkdir -p "$RUN"
export PYTHONHASHSEED="$SEED" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
"$ORIGIN_MT_PYTHON" -c 'import os,sys; os.environ["CUDA_LAUNCH_BLOCKING"]="0"; os.execv(sys.executable,[sys.executable]+sys.argv[1:])' "$SCRIPT_DIR/train_full_origin.py" "$RUN"
