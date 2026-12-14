#!/usr/bin/env bash
set -euo pipefail
R="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
W="$(dirname -- "$(dirname -- "$R")")"
export PROJECT_ROOT="$R/code" QMER_CACHE_CONFIG="$R/cache_config.json"
export PYTHONPATH="$W/runtime/rdkit2026031:$R:$R/code"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 N_JOBS=1
export DATA_DIR="$R/data"
unset QMER_PILOT
exec > >(tee "$R/console.log") 2>&1
trap 'rc=$?; echo "$rc" > "$R/exit_code.txt"' EXIT
"${MEGAN_PYTHON:-python3}" "$R/supervisor.py"
