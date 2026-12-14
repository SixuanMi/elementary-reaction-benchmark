#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
run="$root/runs/${1:?run name}"
stage=${2:?cache or train}
part=${3:-0}
parts=${4:-2}
source env/activate.sh
export PYTHONPATH="$root:$root/runtime:$root/../WLDN/runtime_fixed"
export WLDN_KEEP_H=1 TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2
mkdir -p "$run/logs"
logdir=$(mktemp -d "$run/logs/$stage-$part-XXXXXXXX")
exec > >(tee "$logdir/job.log") 2>&1
trap 'echo $? > "$logdir/exit_code"' EXIT
case "$stage" in
    cache|finalize)
        src="$root/../WLDN/runs/fulltrain_20261106"
        prep=(python -m charged.full_core_cache --train "$src/train.proc" --val "$src/val.proc"
            --preparation "$src/preparation.json" --cache "$run/cache" --seed 42 --batch-size 128
            --batches-per-shard 32 --workers "${SLURM_CPUS_PER_TASK:-4}" --parts "$parts" --part "$part")
        if [[ $stage == cache ]]; then
            "${prep[@]}"
            touch "$run/cache/finished-part-$part-of-$parts"
            for ((i=0;i<parts;i++)); do
                if [[ ! -e "$run/cache/finished-part-$i-of-$parts" ]]; then exit 0; fi
            done
        fi
        (
            flock 9
            if [[ ! -e "$run/cache/manifest.json" ]]; then "${prep[@]}" --finalize; fi
        ) 9>"$run/cache/finalize.lock"
        ;;
    train)
        test -s "$run/cache/manifest.json"
        python -m charged.medium_gpu --out "$logdir" -- python -m charged.full_core_train \
            --cache "$run/cache" --out "$run/core" --seed 42 --lr .001 --decay .9 \
            --epochs 10 --patience 2 --prefetch 12 --checkpoint-every 1000 --log-every 200
        ;;
    *) echo "Unrecognized stage $stage"; exit 2 ;;
esac
