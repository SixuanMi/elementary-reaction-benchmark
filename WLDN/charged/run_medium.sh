#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
stage=${1:?stage}
run="$root/runs/${2:?run name}"
data="$root/data/medium_symmetry_20261127"
mkdir -p "$run/logs"
log="$run/logs/$stage.log"
if [[ -e $log ]]; then echo "Stage already has a log: $log"; exit 2; fi
exec > >(tee "$log") 2>&1
trap 'echo $? > "$run/logs/$stage.exit"' EXIT
source env/activate.sh
export PYTHONPATH="$root:$root/runtime:$root/../WLDN/runtime_fixed"
export WLDN_KEEP_H=1 TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2
workers=${SLURM_CPUS_PER_TASK:-12}
date -u
case "$stage" in
    core-prep)
        python -m charged.medium_core prepare --data "$data" --cache "$run/core-cache" --workers "$workers" --batch 128
        ;;
    core-gpu)
        python -m charged.medium_gpu --out "$run/core-util" -- \
            python -m charged.medium_core train --cache "$run/core-cache" --out "$run/core" --epochs 12
        ;;
    core-long-gpu)
        python -m charged.medium_gpu --out "$run/core-long-util" -- \
            python -m charged.medium_core train --cache "$run/core-cache" --out "$run/core-long" --epochs 96
        ;;
    rank-prep)
        python -m charged.medium_core export --cache "$run/core-cache" --model-dir "$run/core-long" --out "$run"
        python -m charged.medium_rank prepare --proposals "$run/rank_train.core.jsonl" --labels "$data/rank_train.proc" \
            --out "$run/rank-train-cache" --workers "$workers" --budget 150
        python -m charged.medium_rank prepare --proposals "$run/val.core.jsonl" \
            --out "$run/rank-val-cache" --workers "$workers" --budget 150
        ;;
    rank-gpu)
        python -m charged.medium_gpu --out "$run/rank-util" -- \
            python -m charged.medium_rank fit --train-cache "$run/rank-train-cache" --eval-cache "$run/rank-val-cache" \
            --eval-labels "$data/val.proc" --out "$run/rank" --epochs 4 --batch 4 --defer-evaluation
        ;;
    evaluate)
        python -m charged.medium_rank evaluate --eval-cache "$run/rank-val-cache" --eval-labels "$data/val.proc" --out "$run/rank"
        python -m charged.medium_evaluate --data "$data" --logits "$run/val.core.jsonl" --train-logits "$run/rank_train.core.jsonl" \
            --ranked "$run/rank/validation.jsonl" --core-cache "$run/core-cache" --pilot "$run/core" --workers "$workers" --output "$run/validation.metrics.json"
        ;;
    *) echo "Unknown stage $stage"; exit 2 ;;
esac
date -u
