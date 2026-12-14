#!/bin/bash
set -euo pipefail
: "${FLOWER_RDKIT_WHEELS:?}" "${FLOWER_RDKIT_TARGET:?}"
python -m pip install --no-index --no-deps --require-hashes --find-links "$FLOWER_RDKIT_WHEELS" --target "$FLOWER_RDKIT_TARGET" -r "$FLOWER_RDKIT_WHEELS/requirements.txt"
export PYTHONPATH="$FLOWER_RDKIT_TARGET${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import rdkit,numpy,h5py,torch; assert rdkit.__version__=="2026.03.1"; a=numpy.arange(3,dtype="float32"); assert numpy.array_equal(torch.from_numpy(a).numpy(),a); print({"rdkit":rdkit.__version__,"numpy":numpy.__version__,"h5py":h5py.__version__,"torch":torch.__version__},flush=True)'
