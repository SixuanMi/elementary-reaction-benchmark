#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
RUN="${RUN_DIR:-$ROOT/runs/eval_seed${SEED:-2025}}"
ORIGIN_MT_PYTHON="${ORIGIN_MT_PYTHON:-python}"
CHEM_PYTHON="${CHEM_PYTHON:-python}"
mkdir -p "$RUN"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED="${SEED:-2025}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" NVIDIA_TF32_OVERRIDE=0
"$CHEM_PYTHON" "$SCRIPT_DIR/score.py" "$RUN" > "$RUN/scoring.log" 2>&1 & SCORE=$!
"$ORIGIN_MT_PYTHON" -c 'import os,sys; os.environ["CUDA_LAUNCH_BLOCKING"]="0"; os.execv(sys.executable,[sys.executable]+sys.argv[1:])' "$SCRIPT_DIR/infer.py" "$RUN" > "$RUN/inference.log" 2>&1
wait "$SCORE"
test -f "$RUN/scoring_done.json"
echo EVALUATION_COMPLETED
