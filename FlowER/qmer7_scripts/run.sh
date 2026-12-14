#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SEED="${1:?seed required (2025|2026|2027)}"
[[ "$SEED" == 2025 || "$SEED" == 2026 || "$SEED" == 2027 ]]
DATA_DIR="${QMER_FLOWER_DATA:?Set QMER_FLOWER_DATA to prepared FlowER text data directory}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/runs/seed_${SEED}}"
PYTHON_BIN="${PYTHON_BIN:-python}"
mkdir -p "$OUT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED="$SEED"
"$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node=1 "$REPO_ROOT/scripts/run_quantum_ablation.py" --mode r_only --seed "$SEED" --data "$DATA_DIR" --output-dir "$OUT_DIR/r_only" > "$OUT_DIR/training.log" 2>&1
