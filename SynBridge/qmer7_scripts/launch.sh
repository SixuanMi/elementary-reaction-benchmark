#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export SYNBRIDGE_TRAIN_SEED="${1:?training seed required (2025|2026|2027)}"
case "$SYNBRIDGE_TRAIN_SEED" in 2025|2026|2027) ;; *) exit 2 ;; esac
PYTHON_BIN="${PYTHON_BIN:-python}"
NPROC="${NPROC:-8}"
RUN_DIR="${RUN_DIR:-$REPO_ROOT/runs/seed${SYNBRIDGE_TRAIN_SEED}}"
mkdir -p "$RUN_DIR"
export PYTHONPATH="$REPO_ROOT:$SCRIPT_DIR:$SCRIPT_DIR/integration_v1:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
cd "$RUN_DIR"
"$PYTHON_BIN" -u -m torch.distributed.run --standalone --nproc-per-node="$NPROC" "$SCRIPT_DIR/train_ddp.py"
bash "$SCRIPT_DIR/full_test/run.sh" "$PYTHON_BIN"
