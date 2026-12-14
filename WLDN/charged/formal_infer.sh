#!/usr/bin/env bash
# Full test evaluation after the Core and Ranker are locked using validation.
set -euo pipefail
run=$(cd "${1:?formal training run}" && pwd -P)
stage=${2:?select, index, prepare or rank}
root=$(cd "$(dirname "$0")/.." && pwd -P)
scripts="$root/charged/final_infer"
if [[ -f "$root/env/activate.sh" ]]; then source "$root/env/activate.sh"; fi
export WLDN_FORMAL_RUN="$run" COLEY_RUNTIME="$root" WLDN_KEEP_H=1
export PYTHONPATH="$root:$root/charged/ranker_dual_speed:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2 PYTHONDONTWRITEBYTECODE=1
out="$run/test-evaluation"
cd "$scripts"
case "$stage" in
    select) exec python -B gate.py ;;
    index|prepare|rank)
        python -B - <<'PY'
from gate import require_frozen_selection
require_frozen_selection()
PY
        ;;
    *) exit 2;;
esac
if [[ $stage == rank ]]; then exec python -Bu rank.py; fi
export CUDA_VISIBLE_DEVICES=""
core=$(python -c 'import sys,json; print(json.load(open(sys.argv[1]))["prefix"])' "$run/core/selection.json")
for split in ID OOD-size OOD-element; do
    if [[ $stage == index ]]; then python -B prepare.py "$split"; continue; fi
    common=(--cache "$out/$split" --split val --first "${SLURM_PROCID:-0}" --stride "${SLURM_NTASKS:-1}")
    python -Bm charged.full_rank_data score "${common[@]}" --selection "$run/core/selection.json" --checkpoint "$run/core/$core" --allow-cpu
    python -Bm charged.full_rank_data search "${common[@]}" --wide "$root/runs/medium-native-100x1500-20261128-01" --workers "${SLURM_CPUS_PER_TASK:-4}"
done
