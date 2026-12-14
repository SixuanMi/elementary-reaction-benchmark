#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
base="$root/runs/charged-overfit-l40s-01"
run="$root/runs/${1:?new symmetry run name}"
mkdir "$run"
exec > >(tee "$run/job.log") 2>&1
trap 'echo $? > "$run/exit_code"' EXIT
source env/activate.sh
export PYTHONPATH="$root:$root/runtime:$root/../WLDN/runtime_fixed"
export WLDN_KEEP_H=1 TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2
python gpu_probe.py "$run/gpu.json" compat
sha256sum charged/*.py charged/run_symmetry.sh "$base/data/train.proc" "$base/data/clear/train.proc" \
    data/qmer_charge_smoke_20261127/{train,val}.proc > "$run/source.sha256"
python -m unittest -v charged.test_symmetry charged.test_joint_search charged.test_scoring
echo "Restoring old checkpoint with unchanged input schema"
python -m charged.core infer --reactants "$base/data/reactants.smi" --model-dir "$base/main/core" \
    --output "$run/legacy.core.jsonl" --batch 16
python - "$base/main/core.jsonl" "$run/legacy.core.jsonl" <<'PY'
import json, sys
import numpy as np
from pathlib import Path
a,b = (list(map(json.loads, Path(path).read_text().splitlines())) for path in sys.argv[1:])
assert len(a) == len(b) == 16
for old, restored in zip(a, b):
    assert old["reactant"] == restored["reactant"] and "symmetry" not in restored
    for head in ("bonds", "charges"):
        x, y = (np.asarray(sorted(row[head])) for row in (old, restored))
        np.testing.assert_array_equal(x[:, :-1], y[:, :-1])
        np.testing.assert_allclose(x[:, -1], y[:, -1], atol=2e-4, rtol=1e-5)
print("Verified legacy checkpoint on all 16 rows")
PY
for cohort in main clear; do
    data="$base/data"
    steps=2000
    if [[ $cohort == clear ]]; then data="$base/data/clear"; steps=1600; fi
    out="$run/$cohort"
    mkdir "$out"
    rows=$(wc -l < "$data/train.proc")
    echo "Training canonical Core on $cohort"
    python -m charged.overfit_core --train "$data/train.proc" --out "$out/core" --steps "$steps" --symmetry canonical
    python -m charged.core infer --reactants "$data/reactants.smi" --model-dir "$out/core" \
        --output "$out/core.jsonl" --batch "$rows"
    if [[ $cohort == main ]]; then
        v="$run/renumbered"
        python -m charged.symmetry_metamorphic prepare --data "$data" --out "$v"
        python -m charged.core infer --reactants "$v/variants.smi" --model-dir "$out/core" \
            --output "$v/core.jsonl" --batch "$rows"
        python -m charged.symmetry_metamorphic check --data "$data" --out "$v" --baseline "$out/core.jsonl" --logits "$v/core.jsonl"
    fi
    echo "Training Rank-Diff on $cohort"
    python -m charged.overfit_rank --labels "$data/train.proc" --proposals "$out/core.jsonl" \
        --out "$out/rank" --epochs 120 --budget 32 --hidden 500 --depth 3
    for budget in 32 1500; do
        python -m charged.ranker infer --proposals "$out/core.jsonl" --checkpoint "$out/rank/joint/model" \
            --budget "$budget" --top-k "$budget" --output "$out/pred-$budget.jsonl"
        python -m charged.symmetry_score "$data/train.proc" "$out/core.jsonl" "$out/pred-$budget.jsonl" "$out/result-$budget.json"
        old="$base/$cohort"
        python -m charged.symmetry_score "$data/train.proc" "$old/core.jsonl" "$old/pred-$budget.jsonl" "$out/baseline-$budget.json"
    done
done
echo "Training from scratch on the separate frozen 128/32 split"
data="$root/data/qmer_charge_smoke_20261127"
out="$run/heldout"
mkdir "$out"
python -m charged.core train --train "$data/train.proc" --model-dir "$out/core" --steps 768 --batch 8 \
    --hidden 300 --depth 3 --seed 42 --symmetry canonical
for split in train val; do
    python -m charged.core infer --reactants "$data/$split.smi" --model-dir "$out/core" --batch 8 \
        --output "$out/$split.core.jsonl"
done
python -m charged.ranker train --proposals "$out/train.core.jsonl" --labels "$data/train.proc" \
    --epochs 1 --budget 32 --hidden 500 --depth 3 --checkpoint "$out/rank/model"
python -m charged.ranker infer --proposals "$out/val.core.jsonl" --checkpoint "$out/rank/model" \
    --budget 32 --top-k 32 --output "$out/val.pred.jsonl"
python -m charged.symmetry_score "$data/val.proc" "$out/val.core.jsonl" "$out/val.pred.jsonl" "$out/result-32.json"
python -m charged.symmetry_score "$data/val.proc" "$root/runs/charge-head-l40s-02/val.core.jsonl" \
    "$root/runs/joint-bq-l40s-02/val.learned.pred.jsonl" "$out/baseline-32.json"
