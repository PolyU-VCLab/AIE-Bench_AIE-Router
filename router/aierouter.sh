#!/bin/bash
# =============================================================================
#  AIE-Router (Pipeline V2, Routed) — API editing backends
#  (GPT-Image / Gemini image editing through OpenAI-compatible APIs)
#
#  Usage (run from the repo root):
#    bash router/aierouter.sh <num_chunks> <chunk_idx> [backend_model]
#  Example:
#    bash router/aierouter.sh 1 0 gpt-image-2.5-flare
#
#  Available backend_model values:
#    gpt-image-2.5-flare (default)        -> GPT-Image API
#    gemini-3.1-flash-image-preview       -> Gemini API (nanobanana2)
#
#  Required environment:
#    OPENAI_API_KEY         API key for the agent LLM and image-editing APIs
#    AGENT_API_BASE         agent LLM endpoint      (default: https://api.openai.com/v1)
#    GPTIMAGE_API_BASE      GPT-Image endpoint      (default: https://api.openai.com/v1)
#    GEMINI_EDIT_API_BASE   Gemini editing endpoint, WITHOUT the /v1 suffix
#  Optional:
#    AGENT_MODEL      agent model for triage/enhance/evaluate (default: gpt-5.6-sol)
#    CONTROLLER_ADDR  grounded_sam controller (default: http://localhost:20001)
#    BENCH_JSON       benchmark json (default: data/benchmark.json)
# =============================================================================
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: bash router/aierouter.sh <num_chunks> <chunk_idx> [backend_model]"
    exit 1
fi

NUM_CHUNKS=$1
CHUNK_IDX=$2
BACKEND_MODEL=${3:-"gpt-image-2.5-flare"}

CONTROLLER_ADDR="${CONTROLLER_ADDR:-http://localhost:20001}"
AGENT_API_BASE="${AGENT_API_BASE:-https://api.openai.com/v1}"
AGENT_API_KEY="${OPENAI_API_KEY:?OPENAI_API_KEY is required}"
AGENT_MODEL="${AGENT_MODEL:-gpt-5.6-sol}"
GPTIMAGE_API_BASE="${GPTIMAGE_API_BASE:-https://api.openai.com/v1}"
GPTIMAGE_API_KEY="${GPTIMAGE_API_KEY:-$OPENAI_API_KEY}"
GEMINI_EDIT_API_BASE="${GEMINI_EDIT_API_BASE:-https://your-gemini-compatible-endpoint.example.com}"
GEMINI_EDIT_API_KEY="${GEMINI_EDIT_API_KEY:-$OPENAI_API_KEY}"
BENCH_JSON="${BENCH_JSON:-data/benchmark.json}"

case "$BACKEND_MODEL" in
    gpt-image-2.5-flare)                BASELINE_NAME="aierouter_gptimage25" ;;
    gpt-image-2)                        BASELINE_NAME="aierouter_gptimage2" ;;
    gpt-image-1.5)                      BASELINE_NAME="aierouter_gptimage15" ;;
    gemini-3.1-flash-image-preview)     BASELINE_NAME="aierouter_nanobanana2" ;;
    gemini-3-pro-image-preview)         BASELINE_NAME="aierouter_nanobananapro" ;;
    gemini-2.5-flash-image)             BASELINE_NAME="aierouter_nanobanana" ;;
    *)                                  BASELINE_NAME="aierouter_${BACKEND_MODEL}" ;;
esac

echo "========================================"
echo "num-chunks    : $NUM_CHUNKS"
echo "chunk-idx     : $CHUNK_IDX"
echo "backend-model : $BACKEND_MODEL"
echo "agent model   : $AGENT_MODEL"
echo "baseline-name : $BASELINE_NAME"
echo "controller    : $CONTROLLER_ADDR"
echo "========================================"

python router/aierouter.py \
    --num-chunks "$NUM_CHUNKS" \
    --chunk-idx "$CHUNK_IDX" \
    --backend-model "$BACKEND_MODEL" \
    --baseline-name "$BASELINE_NAME" \
    --controller-address "$CONTROLLER_ADDR" \
    --agent-api-base "$AGENT_API_BASE" \
    --agent-api-key "$AGENT_API_KEY" \
    --agent-model "$AGENT_MODEL" \
    --gptimage-api-base "$GPTIMAGE_API_BASE" \
    --gptimage-api-key "$GPTIMAGE_API_KEY" \
    --gemini-edit-api-base "$GEMINI_EDIT_API_BASE" \
    --gemini-edit-api-key "$GEMINI_EDIT_API_KEY" \
    --json-path "$BENCH_JSON" \
    --max-edit-attempts 3 \
    --resume
