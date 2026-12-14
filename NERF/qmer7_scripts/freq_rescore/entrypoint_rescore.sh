#!/bin/bash
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$(dirname "$(dirname "$base")")/audit_rdkit20260301_20261109/rdkit_runtime"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RESCORE_WORKERS=36
"${NERF_PYTHON:-python3}" "$base/rescore_freq_3seeds.py"
