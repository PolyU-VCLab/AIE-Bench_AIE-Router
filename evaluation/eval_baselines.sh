#!/bin/bash
# =============================================================================
#  Evaluate non-agentic baseline results with the GPT evaluator
#  (evaluation/eval_baselines_gpt.py).
#
#  Usage (run from the repo root):
#    bash evaluation/eval_baselines.sh <model_dir_1> [model_dir_2 ...]
#  Example:
#    bash evaluation/eval_baselines.sh gptimage25 nanobanana2 firered
#
#  Required environment:
#    OPENAI_API_KEY        evaluator LLM API key
#    OPENAI_API_ENDPOINT   evaluator LLM endpoint (OpenAI-compatible, optional)
#  Optional overrides:
#    BENCH_JSON   benchmark json (default: data/benchmark.json)
#    RESULTS_DIR  root of per-model editing results (default: inference_scripts/results)
#    OUT_DIR      output root for eval scores (default: inference_scripts/results_score)
#    LOG_DIR      log directory (default: inference_scripts/logs)
#    CONTROLLER   grounded_sam controller address (default: http://localhost:20001)
# =============================================================================
set -euo pipefail

if [ "$#" -eq 0 ]; then
    echo "Usage: bash evaluation/eval_baselines.sh <model_dir_1> [model_dir_2 ...]"
    exit 1
fi

BENCH_JSON="${BENCH_JSON:-data/benchmark.json}"
RESULTS_DIR="${RESULTS_DIR:-inference_scripts/results}"
OUT_DIR="${OUT_DIR:-inference_scripts/results_score}"
LOG_DIR="${LOG_DIR:-inference_scripts/logs}"
CONTROLLER="${CONTROLLER:-http://localhost:20001}"
mkdir -p "$LOG_DIR"

# Parallel launch: one evaluator process per model directory.
for BASE_NAME in "$@"; do
    LOG_FILE="$LOG_DIR/eval_${BASE_NAME}.log"
    echo "$(date '+%Y-%m-%d %H:%M:%S') launching evaluation: $BASE_NAME -> $LOG_FILE"
    python evaluation/eval_baselines_gpt.py \
        --model-dir-name "$BASE_NAME" \
        --benchmark-json "$BENCH_JSON" \
        --results-base-dir "$RESULTS_DIR" \
        --out-dir "$OUT_DIR" \
        --controller-address "$CONTROLLER" \
        >> "$LOG_FILE" 2>&1 &
done

wait
echo "All evaluation jobs finished."
