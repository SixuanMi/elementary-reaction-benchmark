#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
data="$root/data/qmer_charge_smoke_20261127"
run="$root/runs/${1:?new run name}"
core_steps=${2:-96}
mkdir "$run"
exec > >(tee "$run/job.log") 2>&1
trap 'echo $? > "$run/exit_code"' EXIT
source env/activate.sh
export PYTHONPATH="$root:$root/runtime:$root/../WLDN/runtime_fixed"
export WLDN_KEEP_H=1 TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2
python gpu_probe.py "$run/gpu.json" compat
sha256sum charged/*.py charged/run_smoke.sh qmer_settings.py > "$run/source.sha256"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv -l 1 > "$run/gpu_processes.csv" &
monitor=$!
trap 'status=$?; kill "$monitor" || true; echo "$status" > "$run/exit_code"' EXIT

echo "Training Core on unfiltered QMER examples"
python -m charged.core train --train "$data/train.proc" --model-dir "$run/core" --steps "$core_steps" --batch 8 --hidden 300 --depth 3 --seed 42
for split in train val controls; do
    python -m charged.core infer --reactants "$data/$split.smi" --model-dir "$run/core" --output "$run/$split.core.jsonl" --batch 8
done
echo "Training Ranker on paired bond and charge predictions"
python -m charged.ranker train --proposals "$run/train.core.jsonl" --labels "$data/train.proc" --checkpoint "$run/rank/model" --epochs 1 --budget 32 --hidden 500 --depth 3
for split in val controls; do
    python -m charged.ranker infer --proposals "$run/$split.core.jsonl" --checkpoint "$run/rank/model" --output "$run/$split.pred.jsonl" --budget 32 --top-k 10
    python -m charged.evaluate "$data/$split.proc" "$run/$split.pred.jsonl" "$run/$split.metrics.json"
    python -m charged.perfect_scores "$data/$split.proc" "$run/$split.core.jsonl" "$run/$split.perfect.jsonl"
    python -m charged.ranker infer --proposals "$run/$split.perfect.jsonl" --checkpoint "$run/rank/model" --output "$run/$split.perfect.pred.jsonl" --budget 32 --top-k 10
    python -m charged.evaluate "$data/$split.proc" "$run/$split.perfect.pred.jsonl" "$run/$split.perfect.metrics.json" --perfect
done
python - "$run" <<'PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
def rows(name): return list(map(json.loads, (p/name).read_text().splitlines()))
learned=rows("controls.pred.jsonl")
perfect=rows("controls.perfect.pred.jsonl")
assert learned[0]["reactant"] == learned[1]["reactant"]
# Numeric roundoff can differ by batch position. Product/order must agree.
assert [v["product"] for v in learned[0]["candidates"]] == [v["product"] for v in learned[1]["candidates"]]
assert perfect[0]["direct"]["product"] != perfect[1]["direct"]["product"]
print("Collision with identical R+B distinguishes both oracle charge assignments")
PY
echo "Checking that the learned charge head can fit a fixed training reaction"
head -n 1 "$data/train.proc" > "$run/one.proc"
head -n 1 "$data/train.smi" > "$run/one.smi"
python -m charged.core train --train "$run/one.proc" --model-dir "$run/one-core" --steps 180 --batch 1 --hidden 128 --depth 3 --seed 42
python -m charged.core infer --reactants "$run/one.smi" --model-dir "$run/one-core" --output "$run/one.jsonl" --batch 1
python - "$run" <<'PY'
import json, sys
from pathlib import Path
from charged.edits import direct_edit, parse_label
p = Path(sys.argv[1])
gold = parse_label((p/"one.proc").read_text().split()[1])
pred = json.loads((p/"one.jsonl").read_text())
learned = direct_edit(pred["bonds"], pred["charges"])
result = dict(gold_charges=gold.charges, predicted_charges=learned.charges,
              exact_charge_set=learned.charges == gold.charges, training_subset_row=1)
(p/"one.metrics.json").write_text(json.dumps(result, indent=2)+"\n")
print(result)
assert gold.charges and result["exact_charge_set"]
PY
