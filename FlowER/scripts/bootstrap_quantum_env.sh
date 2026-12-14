#!/bin/bash
# Source this file; install only the missing pinned dependency into this run.
set -euo pipefail
: "${FLOWER_DEPENDENCY_WHEELS:?}" "${FLOWER_DEPENDENCY_TARGET:?}"
python -c 'import sys,numpy; assert sys.version_info[:2]==(3,10); assert numpy.__version__=="1.26.4"'
python -m pip install --no-index --no-deps --require-hashes --find-links "$FLOWER_DEPENDENCY_WHEELS" --target "$FLOWER_DEPENDENCY_TARGET" -r "$FLOWER_DEPENDENCY_WHEELS/requirements.txt"
export PYTHONPATH="$FLOWER_DEPENDENCY_TARGET${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import h5py,numpy,torch,rdkit; assert h5py.__version__=="3.11.0"; assert numpy.__version__=="1.26.4"; print({"h5py":h5py.__version__,"numpy":numpy.__version__,"torch":torch.__version__,"rdkit":rdkit.__version__},flush=True)'
