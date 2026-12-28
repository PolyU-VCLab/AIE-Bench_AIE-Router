#!/bin/bash
# =============================================================================
#  Start a JoyAI-Image-Edit editing worker and register it on the controller.
#
#  The worker can run on a local or remote GPU host: it registers its own
#  address (host:port) with the controller at <controller_url>, so the
#  controller (and the router/evaluator calling it) must be able to reach this
#  machine on WORKER_PORT.
#
#  Usage:
#    bash tool_server/scripts/start_joyai_worker.sh <controller_url> [gpu_id]
#  Examples:
#    bash tool_server/scripts/start_joyai_worker.sh http://localhost:20001 0
#    bash tool_server/scripts/start_joyai_worker.sh http://<controller-host>:20001 1
#
#  Environment overrides:
#    MODEL_PATH   JoyAI-Image-Edit checkpoint
#                 (default /path/to/ckpt/JoyAI-Image-Edit-Diffusers)
#    MODEL_NAME   model name registered on the controller (default joyaiedit)
#    WORKER_PORT  worker port (default 20011)
# =============================================================================
set -euo pipefail

CONTROLLER_URL="${1:?usage: start_joyai_worker.sh <controller_url> [gpu_id]}"
export CUDA_VISIBLE_DEVICES="${2:-0}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
cd "$REPO_ROOT/tool_server/tool_workers/online_workers"

python joyaiimageedit_worker.py \
    --controller-address "$CONTROLLER_URL" \
    --model-name  "${MODEL_NAME:-joyaiedit}" \
    --model-path  "${MODEL_PATH:-/path/to/ckpt/JoyAI-Image-Edit-Diffusers}" \
    --port        "${WORKER_PORT:-20011}"
