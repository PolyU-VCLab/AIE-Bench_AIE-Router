#!/bin/bash
# =============================================================================
#  AIE-Router (Pipeline V2, Routed) — controller backend
#  Both segmentation (grounded_sam) and the editing model are local workers
#  registered on the same tool-server controller.
#
#  Usage (run from the repo root):
#    bash router/aierouter_controller.sh <num_chunks> <chunk_idx> [backend_model]
#  Example:
#    bash router/aierouter_controller.sh 10 0 qwenimageedit
#
#  backend_model = editing worker name registered on the controller, e.g.:
#    qwenimageedit (default) | fluxkontext | firerededit | longcatedit | joyaiedit
#
#  Required environment:
#    OPENAI_API_KEY   API key for the agent LLM (triage / enhance / evaluate)
#  Optional:
#    AGENT_API_BASE   agent LLM endpoint (default: https://api.openai.com/v1)
#    AGENT_MODEL      agent model name (default: gpt-5.6-luna)
#    CONTROLLER_ADDR  tool-server controller (default: http://localhost:20001)
#    BENCH_JSON       benchmark json (default: data/benchmark.json)
# =============================================================================
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: bash router/aierouter_controller.sh <num_chunks> <chunk_idx> [backend_model]"
    exit 1
fi

NUM_CHUNKS=$1
CHUNK_IDX=$2
BACKEND_MODEL=${3:-"qwenimageedit"}

CONTROLLER_ADDR="${CONTROLLER_ADDR:-http://localhost:20001}"
AGENT_API_BASE="${AGENT_API_BASE:-https://api.openai.com/v1}"
AGENT_API_KEY="${OPENAI_API_KEY:?OPENAI_API_KEY is required}"
AGENT_MODEL="${AGENT_MODEL:-gpt-5.6-luna}"
BENCH_JSON="${BENCH_JSON:-data/benchmark.json}"

BASELINE_NAME="aierouter_${BACKEND_MODEL}"

echo "========================================"
echo "num-chunks     : $NUM_CHUNKS"
echo "chunk-idx      : $CHUNK_IDX"
echo "editing worker : $BACKEND_MODEL"
echo "agent model    : $AGENT_MODEL"
echo "baseline-name  : $BASELINE_NAME"
echo "controller     : $CONTROLLER_ADDR"
echo "========================================"

python router/aierouter_controller.py \
    --num-chunks "$NUM_CHUNKS" \
    --chunk-idx "$CHUNK_IDX" \
    --backend-model "$BACKEND_MODEL" \
    --baseline-name "$BASELINE_NAME" \
    --controller-address "$CONTROLLER_ADDR" \
    --agent-api-base "$AGENT_API_BASE" \
    --agent-api-key "$AGENT_API_KEY" \
    --agent-model "$AGENT_MODEL" \
    --json-path "$BENCH_JSON" \
    --max-edit-attempts 3 \
    --resume
