#!/usr/bin/env bash
set -euo pipefail
root=$1
out=$2
mkdir -p "$out"
cd "$root"
source env/activate.sh
export PYTHONPATH="$root:$root/runtime:$root/../WLDN/runtime_fixed" COLEY_RUNTIME="$root/runtime" WLDN_KEEP_H=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2 PYTHONDONTWRITEBYTECODE=1 TZ=UTC
nvidia-smi --query-gpu=name --format=csv,noheader > "$out/devices.txt"
[[ $(grep -c 'L40S' "$out/devices.txt") == 4 ]]
stdbuf -oL nvidia-smi --query-gpu=timestamp,index,utilization.gpu --format=csv,noheader,nounits -l 1 > "$out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
for stage in start resume; do python -Bu charged/three_seed_v2/smoke.py "$root" "$out" "$stage" > "$out/$stage.log" 2>&1; done
