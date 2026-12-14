set -euo pipefail
code="$(cd "$(dirname "$0")" && pwd)"
py="${1:?job python}"
export TQDM_DISABLE=1
run="$code/../seed$SYNBRIDGE_TRAIN_SEED/full_test128"
mkdir -p "$run"
exec >>"$run/inference.log" 2>&1
"$py" "$code/select_checkpoint.py"
"$py" -u -m torch.distributed.run --standalone --nproc-per-node=8 "$code/infer_first100.py"
"$py" "$code/score_full.py" --prepare
"$py" -u -m torch.distributed.run --standalone --nproc-per-node=8 "$code/infer.py"
"$py" "$code/score_full.py"
