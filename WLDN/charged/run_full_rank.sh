#!/usr/bin/env bash
set -euo pipefail
root=${1:?WLDN_coley root}
run=${2:?run directory}
stage=${3:?core, select, index, prepare, or train}
part=${4:-${SLURM_PROCID:-0}}
parts=${5:-${SLURM_NTASKS:-1}}
if [[ -f "$root/env/activate.sh" ]]; then source "$root/env/activate.sh"; fi
src="$root"
export PYTHONPATH="$src:$root/charged/ranker_dual_speed:${PYTHONPATH:-}" COLEY_RUNTIME="$root"
export WLDN_KEEP_H=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2
if [[ -e "$run/core-epoch15" ]]; then
    echo "Historical epoch-15 run. Choose a fresh formal run directory. Archived replay uses its original launch.sh." >&2
    exit 2
fi
mkdir -p "$run/logs" "$run/cache"
logdir=$(mktemp -d "$run/logs/$stage-$part-XXXXXXXX")
exec > >(tee "$logdir/job.log") 2>&1
trap 'echo $? > "$logdir/exit_code"' EXIT
cd "$src"
cache="$run/cache"
wide=${WLDN_WIDE_DIR:-$root/wide_search_impl}
core_cache=${CORE_CACHE:-$run/core-cache}
training=${CORE_TRAINING:-$run/core-training}
if [[ $stage != core && $stage != select ]]; then
    read -r seed model < <(python - "$run/core" <<'PY'
from pathlib import Path
import sys
from charged.formal_core import read, verify_selection
p = Path(sys.argv[1]); lock = verify_selection(p, read(p/"selection.json")["seed"])
print(lock["seed"],lock["prefix"])
PY
)
    ckpt="$run/core/$model"
fi
case "$stage" in
    core|select)
        seed=${CORE_SEED:?Set CORE_SEED for this independent formal training run}
        if [[ $stage == core ]]; then
            python -m charged.full_core_train --cache "$core_cache" --out "$training" --seed "$seed" \
                --lr .001 --decay .9 --epochs 50 --patience 51 --prefetch 12
        fi
        python -m charged.formal_core select --training "$training" --manifest "$core_cache/manifest.json" \
            --seed "$seed" --out "$run/core"
        ;;
    index)
        srcdata=${WLDN_PROC_DIR:-${QMER_DATA_DIR:?Set WLDN_PROC_DIR or QMER_DATA_DIR containing train.proc and val.proc}}
        scratch=$(mktemp -d)
        if [[ ! -s "$cache/manifest.json" ]]; then
            python -m charged.full_rank_data index --cache "$scratch" --train "$srcdata/train.proc" \
                --val "$srcdata/val.proc" --seed "$seed" --queries-per-shard 128
            python - "$scratch" "$cache" <<'PY'
import json, os, shutil, sys
from pathlib import Path
src, dest = map(Path, sys.argv[1:])
m = json.loads((src/'manifest.json').read_text())
expected = {'train': (2808778, 661386, '4166eb9225400e2f71b06decb889068d8ad062c66324561ea8c9675d5c14f2fe'),
            'val': (351080, 74041, 'b5123089a3493b161014d124837611ac374f7276f9c806b42a4192e6bfde0e15')}
for split, (rows, unique, sha) in expected.items():
    entry = m['splits'][split]
    if (entry['rows'], entry['queries'], entry['sha256']) != (rows, unique, sha):
        raise ValueError(f'Unexpected {split} data: {entry}')
for name in ('input-train.sqlite', 'input-val.sqlite', 'manifest.json'):
    temp = dest / (name + '.index.tmp')
    shutil.copyfile(src/name, temp)
    os.replace(temp, dest/name)
PY
        fi
        ;;
    prepare)
        export CUDA_VISIBLE_DEVICES=""
        while [[ ! -s "$cache/manifest.json" ]]; do sleep 5; done
        python -c 'import sys; from charged.formal_core import verify_training_index; verify_training_index(sys.argv[1],int(sys.argv[2]))' "$cache" "$seed"
        for split in train val; do
            shards=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["splits"][sys.argv[2]]["shards"])' "$cache/manifest.json" "$split")
            for ((first=part;first<shards;first=end)); do
                block=24
                if ((first==part)); then block=1; fi
                end=$((first+block*parts))
                upper=$((end<shards ? end : shards))
                common=(--cache "$cache" --split "$split" --first "$first" --end "$upper" --stride "$parts")
                python -m charged.full_rank_data score "${common[@]}" --allow-cpu --checkpoint "$ckpt" \
                    --selection "$run/core/selection.json"
                python -m charged.full_rank_data search "${common[@]}" --wide "$wide" \
                    --workers "${RANK_SEARCH_WORKERS:-18}" --wait-seconds 0
            done
        done
        ;;
    train)
        bash "$root/charged/run_formal_rank.sh" "$run" "$seed" "${FORMAL_GPUS:-4}"
        ;;
    *) echo "Unknown training stage $stage"; exit 2;;
esac
