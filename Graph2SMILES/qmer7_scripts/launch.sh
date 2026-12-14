#!/usr/bin/env bash
set -euo pipefail
RUN_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
cd "$RUN_DIR"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
exec "$PYTHON_BIN" -u "$RUN_DIR/train_gpu.py" "$RUN_DIR" > "$RUN_DIR/train_stdout.log" 2>&1
