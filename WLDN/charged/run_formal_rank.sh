#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
run=$(cd "${1:?formal run directory with core and cache}" && pwd)
seed=${2:?seed}
cards=${3:-4}
source "$root/env/activate.sh"
export PYTHONPATH="$root:$root/runtime:$root/../WLDN/runtime_fixed"
export PYTHONDONTWRITEBYTECODE=1 WLDN_KEEP_H=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=2
cd "$root"
mkdir -p "$run/logs"
log=$(mktemp -d "$run/logs/rank-train-XXXXXXXX")
exec > >(tee "$log/job.log") 2>&1
TZ=UTC stdbuf -oL nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used \
    --format=csv,noheader,nounits -lms 1000 > "$log/gpu.csv" &
monitor=$!
finish() { local code=$?; kill "$monitor" 2>/dev/null || true; echo "$code" > "$log/exit_code"; }
trap finish EXIT
python -u -m charged.formal_rank_train --cache "$run/cache" --out "$run/ranker" --seed "$seed" --gpus "$cards" &
trainer=$!
trap 'kill -TERM "$trainer" 2>/dev/null || true' TERM INT
set +e
while true; do
    wait "$trainer"
    status=$?
    if ! kill -0 "$trainer" 2>/dev/null; then break; fi
done
exit "$status"
