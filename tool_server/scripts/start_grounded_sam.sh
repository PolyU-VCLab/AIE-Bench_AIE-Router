#!/bin/bash
# =============================================================================
#  Start the Grounded-SAM worker (GroundingDINO + SAM 2) and register it on the
#  controller under the model name "grounded_sam".
#
#  Usage:
#    bash tool_server/scripts/start_grounded_sam.sh <controller_url> [gpu_id]
#  Example:
#    bash tool_server/scripts/start_grounded_sam.sh http://localhost:20001 0
#
#  Checkpoints (override via environment variables):
#    GROUNDING_DINO_CKPT   groundingdino_swint_ogc.pth
#    GROUNDING_DINO_CONFIG GroundingDINO_SwinT_OGC.py (a copy ships in
#                          tool_server/.../groundingdino/config/)
#    SAM2_CKPT             sam2.1_hiera_large.pt
#    SAM2_CONFIG           sam2 config name (resolved inside the sam2 package)
# =============================================================================
set -euo pipefail

CONTROLLER_URL="${1:?usage: start_grounded_sam.sh <controller_url> [gpu_id]}"
export CUDA_VISIBLE_DEVICES="${2:-0}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
cd "$REPO_ROOT/tool_server/tool_workers/online_workers"

python grounded_sam_worker.py \
    --controller-address "$CONTROLLER_URL" \
    --model-path   "${GROUNDING_DINO_CKPT:-/path/to/ckpt/Grounded-SAM/GroundingDINO/groundingdino_swint_ogc.pth}" \
    --model-config "${GROUNDING_DINO_CONFIG:-$REPO_ROOT/tool_server/tool_workers/online_workers/groundingdino/config/GroundingDINO_SwinT_OGC.py}" \
    --sam2-checkpoint "${SAM2_CKPT:-/path/to/sam2/checkpoints/sam2.1_hiera_large.pt}" \
    --sam2-config "${SAM2_CONFIG:-configs/sam2.1/sam2.1_hiera_l.yaml}"
