#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
run="$root/runs/${1:?new overfit run name}"
mkdir "$run"
exec > >(tee "$run/job.log") 2>&1
trap 'echo $? > "$run/exit_code"' EXIT
source env/activate.sh
export PYTHONPATH="$root:$root/runtime:$root/../WLDN/runtime_fixed"
export WLDN_KEEP_H=1 TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2
python gpu_probe.py "$run/gpu.json" compat
sha256sum charged/{core,ranker,graph,search,edits,overfit_core,overfit_data,overfit_rank,overfit_score}.py \
    charged/run_overfit.sh > "$run/source.sha256"
python -m charged.overfit_data --source data/qmer_charge_smoke_20261127 --out "$run/data" --count 16 --clear 4

for cohort in main clear; do
    data="$run/data"
    steps=2000
    if [[ $cohort == clear ]]; then
        data="$run/data/clear"
        steps=1600
    fi
    out="$run/$cohort"
    mkdir "$out"
    echo "Fitting production Core on $cohort for $steps updates"
    python -m charged.overfit_core --train "$data/train.proc" --out "$out/core" --steps "$steps"
    rows=$(wc -l < "$data/train.proc")
    python -m charged.core infer --reactants "$data/reactants.smi" --model-dir "$out/core" \
        --output "$out/core.jsonl" --batch "$rows"
    echo "Fitting joint Rank-Diff and graph-only control on $cohort"
    python -m charged.overfit_rank --labels "$data/train.proc" --proposals "$out/core.jsonl" \
        --out "$out/rank" --epochs 120 --budget 32 --hidden 500 --depth 3
    python -m charged.ranker infer --proposals "$out/core.jsonl" --checkpoint "$out/rank/joint/model" \
        --budget 32 --top-k 32 --output "$out/pred-32.jsonl"
    python -m charged.overfit_score "$data/train.proc" "$out/core.jsonl" "$out/pred-32.jsonl" "$out/result-32.json"
done

for cohort in main clear; do
    data="$run/data"
    if [[ $cohort == clear ]]; then data="$run/data/clear"; fi
    out="$run/$cohort"
    echo "Restoring the same weights at the production inference budget for $cohort"
    python -m charged.ranker infer --proposals "$out/core.jsonl" --checkpoint "$out/rank/joint/model" \
        --top-k 1500 --output "$out/pred-1500.jsonl"
    python -m charged.overfit_score "$data/train.proc" "$out/core.jsonl" "$out/pred-1500.jsonl" "$out/result-1500.json"
done
