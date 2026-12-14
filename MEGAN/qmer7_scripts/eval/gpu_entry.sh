#!/usr/bin/env bash
set -euo pipefail
E="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
W="$(dirname -- "$(dirname -- "$E")")"
export PROJECT_ROOT="$E/code" QMER_CACHE_CONFIG="$E/cache_config.json"
export PYTHONPATH="$W/runtime/rdkit2026031:$E:$E/code"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 N_JOBS=1
export DATA_DIR="$W/runs/formal_wide_elements_three_seed_20261113/data"
unset QMER_PILOT
exec > >(tee "$E/console.log") 2>&1
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 10 > "$E/gpu_samples.csv" &
monitor_pid=$!
trap 'rc=$?; kill "$monitor_pid" 2>/dev/null || true; echo "$rc" > "$E/exit_code.txt"' EXIT
nvidia-smi > "$E/gpu_initial.txt"
CUDA_VISIBLE_DEVICES="" "${MEGAN_PYTHON:-python3}" "$E/preflight.py"
for seed in 2025 2026 2027; do
  "${MEGAN_PYTHON:-python3}" "$E/gpu_acceptance.py" "$seed"
done
"${MEGAN_PYTHON:-python3}" -u "$E/shard_supervisor.py"
