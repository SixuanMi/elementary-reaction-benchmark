#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TRAIN="${TRAIN_DIR:-$ROOT/runs/full_seed${SEED:-2025}}"
EVAL="${EVAL_DIR:-$ROOT/runs/eval_seed${SEED:-2025}}"
CHEM_PYTHON="${CHEM_PYTHON:-python}"
mkdir -p "$TRAIN" "$EVAL"
RUN_DIR="$TRAIN" bash "$SCRIPT_DIR/run_full_origin_seed2026.sh"
"$CHEM_PYTHON" "$ROOT/qmer7_scripts/eval/prepare.py" "$EVAL"
RUN_DIR="$EVAL" bash "$ROOT/qmer7_scripts/eval/run.sh"
echo TRAIN_AND_EVALUATION_COMPLETED
