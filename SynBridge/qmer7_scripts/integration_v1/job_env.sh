set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "$SCRIPT_DIR/../.." && pwd)"
py="${PYTHON_BIN:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
"$py" -c 'import rdkit,torch; assert rdkit.__version__=="2026.03.1"; print(torch.__version__,rdkit.__version__)'
