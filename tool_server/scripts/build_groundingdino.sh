#!/bin/bash
# =============================================================================
#  Build GroundingDINO's deformable-attention CUDA/C++ op in place.
#
#  The Grounded-SAM worker imports the GroundingDINO source snapshot that ships
#  next to it (tool_server/tool_workers/online_workers/groundingdino/). That
#  snapshot is pure Python plus CUDA sources -- the compiled _C extension is
#  not redistributed, so it has to be built once in your environment, producing
#  groundingdino/_C*.so.
#
#  Usage:
#    bash tool_server/scripts/build_groundingdino.sh
#
#  Requirements: a CUDA toolchain (nvcc) matching your torch build, and
#  CUDA_VISIBLE_DEVICES / TORCH_CUDA_ARCH_LIST pointing at a GPU you can see.
#  Without CUDA the script exits non-zero: GroundingDINO needs the CUDA op.
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORKER_DIR="$REPO_ROOT/tool_server/tool_workers/online_workers"

cd "$WORKER_DIR"

if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ] && ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found and TORCH_CUDA_ARCH_LIST is unset." >&2
    echo "       Install the CUDA toolkit or set TORCH_CUDA_ARCH_LIST (e.g. 8.0)." >&2
    exit 1
fi

python setup.py build_ext --inplace

echo
echo "Built:"
ls -1 groundingdino/_C*.so
echo
echo "Check it loads:  python -c 'import groundingdino._C as _C; print(_C)'"
