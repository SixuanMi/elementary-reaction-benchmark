#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
data="$root/data/qmer_charge_smoke_20261127"
stress="$root/data/qmer_joint_controls_20261127"
frozen="$root/runs/charge-head-l40s-02"
run="$root/runs/${1:?new joint run name}"
mkdir "$run"
exec > >(tee "$run/job.log") 2>&1
trap 'echo $? > "$run/exit_code"' EXIT
source env/activate.sh
export PYTHONPATH="$root:$root/runtime:$root/../WLDN/runtime_fixed"
export WLDN_KEEP_H=1 TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2
python gpu_probe.py "$run/gpu.json" compat
sha256sum charged/{core,edits,graph,ranker,search,joint_checks,test_joint_search}.py charged/run_joint_smoke.sh \
    "$frozen"/{train,val,controls}.core.jsonl "$frozen"/{val,controls}.perfect.jsonl > "$run/source.sha256"
python -m unittest -v charged.test_joint_search charged.test_scoring
python -m charged.ranker train --labels "$data/train.proc" --proposals "$frozen/train.core.jsonl" \
    --epochs 1 --budget 32 --hidden 500 --depth 3 --checkpoint "$run/rank/model"
for split in val controls; do
    for variant in learned perfect; do
        args=()
        if [[ $variant == perfect ]]; then
            proposals="$frozen/$split.perfect.jsonl"
            args+=(--perfect)
        else
            proposals="$frozen/$split.core.jsonl"
        fi
        prefix="$run/$split.$variant"
        python -m charged.ranker infer --checkpoint "$run/rank/model" --proposals "$proposals" \
            --budget 32 --top-k 32 --output "$prefix.pred.jsonl"
        python -m charged.evaluate "$data/$split.proc" "$prefix.pred.jsonl" "$prefix.metrics.json" "${args[@]}"
        python -m charged.joint_checks check "$data/$split.proc" "$prefix.pred.jsonl" "$prefix.search.json" "${args[@]}"
    done
done
python -m charged.ranker infer --checkpoint "$run/rank/model" --proposals "$stress/stress.jsonl" \
    --budget 32 --top-k 32 --output "$run/stress.pred.jsonl"
python -m charged.joint_checks check "$stress/stress.proc" "$run/stress.pred.jsonl" "$run/stress.search.json" --stress
# Compare two weights on identical complete candidate pools, keeping learned parameters fixed.
head -n 1 "$stress/stress.jsonl" > "$run/probe.jsonl"
python -m charged.ranker infer --checkpoint "$run/rank/model" --proposals "$run/probe.jsonl" \
    --budget 32 --top-k 32 --lambda-q 0 --output "$run/probe.zero.jsonl"
python -m charged.ranker infer --checkpoint "$frozen/rank/model" --proposals "$run/probe.jsonl" \
    --budget 32 --top-k 32 --output "$run/probe.legacy.jsonl"
python - "$run" <<'PY'
import json, math, sys
from pathlib import Path
p=Path(sys.argv[1])
def read_first(name):
    with (p/name).open() as source:
        return json.loads(next(source))["candidates"]
one={c["product"]:c for c in read_first("stress.pred.jsonl")}
zero={c["product"]:c for c in read_first("probe.zero.jsonl")}
assert len(one) > 1 and one.keys() == zero.keys()
for key,c in one.items():
    other=zero[key]
    assert c["lambda_q"] == 1 and other["lambda_q"] == 0
    assert c["graph_score"] == other["graph_score"]
    assert math.isclose(c["score"] - other["score"], c["charge_logit_sum"], abs_tol=3e-5)
assert any(c["charge_logit_sum"] for c in one.values())
legacy=read_first("probe.legacy.jsonl")
assert legacy and all(c["lambda_q"] == 1 for c in legacy)
result=dict(lambda_zero_and_one_agree_on_graph=True, checked=len(one), legacy_checkpoint_lambda=1)
(p/"lambda-check.json").write_text(json.dumps(result, indent=2)+"\n")
print(result)
PY
