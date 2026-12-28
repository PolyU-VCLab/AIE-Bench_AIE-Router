#!/bin/bash
# =============================================================================
#  Baseline inference launcher — generates edited images for every benchmark
#  sample with a given editing model.
#
#  Usage (run from the repo root):
#    bash inference_scripts/infer_baselines.sh <baseline_name>
#  Supported names:
#    firered | qwen | longcat | joyai | step1x | kontext |
#    fluxklein4b | fluxklein9b |
#    gptimage2 | gptimage15 | gptimage25 | nanobanana | nanobanana2 | nanobananapro
#
#  Notes
#   - Open-weight baselines need their checkpoints downloaded first; set
#     CKPT_ROOT (default: /path/to/ckpt) to the directory that holds them.
#   - API baselines (gptimage*/nanobanana*) need OPENAI_API_KEY (and optionally
#     an OpenAI-compatible endpoint override inside the infer_*.py scripts).
#   - Each open-weight model may need its own conda env (diffusers versions
#     differ); activate the right env before calling this script.
#   - bagel / omnigen / flux2dev from the paper use their own third-party
#     repos and are not included here.
#
#  Environment overrides:
#    BENCH_JSON   benchmark json (default: data/benchmark.json)
#    RESULTS_DIR  output root (default: inference_scripts/results)
#    CKPT_ROOT    checkpoint root (default: /path/to/ckpt)
# =============================================================================
set -euo pipefail

BASE_NAME="${1:?usage: bash inference_scripts/infer_baselines.sh <baseline_name>}"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
JSON_PATH="${BENCH_JSON:-$REPO_ROOT/data/benchmark.json}"
RESULTS_DIR="${RESULTS_DIR:-$REPO_ROOT/inference_scripts/results}"
CKPT_ROOT="${CKPT_ROOT:-/path/to/ckpt}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "$RESULTS_DIR"
JSON_PATH="$(readlink -f "$JSON_PATH")"
RESULTS_DIR="$(readlink -f "$RESULTS_DIR")"

cd "$REPO_ROOT/inference_scripts"

if [ "$BASE_NAME" = "firered" ]; then
    CUDA_VISIBLE_DEVICES=$GPU accelerate launch --num_processes 1 infer_firered.py \
        --model-path "$CKPT_ROOT/FireRed-Image-Edit-1.1" \
        --json-path "$JSON_PATH" --save-path "$RESULTS_DIR"
elif [ "$BASE_NAME" = "qwen" ]; then
    CUDA_VISIBLE_DEVICES=$GPU accelerate launch --num_processes 1 infer_qwen.py \
        --model-path "$CKPT_ROOT/Qwen-Image-Edit-2511" \
        --json-path "$JSON_PATH" --save-path "$RESULTS_DIR"
elif [ "$BASE_NAME" = "longcat" ]; then
    CUDA_VISIBLE_DEVICES=$GPU accelerate launch --num_processes 1 infer_longcat.py \
        --model-path "$CKPT_ROOT/LongCat-Image-Edit" \
        --json-path "$JSON_PATH" --save-path "$RESULTS_DIR"
elif [ "$BASE_NAME" = "joyai" ]; then
    CUDA_VISIBLE_DEVICES=$GPU accelerate launch --num_processes 1 infer_joyai.py \
        --model-path "$CKPT_ROOT/JoyAI-Image-Edit-Diffusers" \
        --json-path "$JSON_PATH" --save-path "$RESULTS_DIR"
elif [ "$BASE_NAME" = "step1x" ]; then
    CUDA_VISIBLE_DEVICES=$GPU accelerate launch --num_processes 1 infer_step1x.py \
        --json-path "$JSON_PATH" --save-path "$RESULTS_DIR"
elif [ "$BASE_NAME" = "kontext" ]; then
    CUDA_VISIBLE_DEVICES=$GPU accelerate launch --num_processes 1 infer_kontext.py \
        --json-path "$JSON_PATH" --save-path "$RESULTS_DIR"
elif [ "$BASE_NAME" = "fluxklein4b" ]; then
    CUDA_VISIBLE_DEVICES=$GPU python infer_fluxklein.py \
        --json-path "$JSON_PATH" --save-path "$RESULTS_DIR" \
        --model-path "$CKPT_ROOT/FLUX.2-klein-4B" --baseline-name fluxklein4b
elif [ "$BASE_NAME" = "fluxklein9b" ]; then
    CUDA_VISIBLE_DEVICES=$GPU python infer_fluxklein.py \
        --json-path "$JSON_PATH" --save-path "$RESULTS_DIR" \
        --model-path "$CKPT_ROOT/FLUX.2-klein-9B" --baseline-name fluxklein9b
elif [ "$BASE_NAME" = "gptimage2" ]; then
    accelerate launch --num_processes 1 infer_gptimage2.py \
        --json-path "$JSON_PATH" --save-path "$RESULTS_DIR"
elif [ "$BASE_NAME" = "gptimage15" ]; then
    accelerate launch --num_processes 1 infer_gptimage2.py \
        --json-path "$JSON_PATH" --save-path "$RESULTS_DIR" \
        --model gpt-image-1.5 --baseline-name gptimage15
elif [ "$BASE_NAME" = "gptimage25" ]; then
    accelerate launch --num_processes 1 infer_gptimage2.py \
        --json-path "$JSON_PATH" --save-path "$RESULTS_DIR" \
        --model gpt-image-2.5-flare --baseline-name gptimage25
elif [ "$BASE_NAME" = "nanobananapro" ]; then
    accelerate launch --num_processes 1 infer_gemini.py \
        --json-path "$JSON_PATH" --save-path "$RESULTS_DIR" \
        --model gemini-3-pro-image-preview --baseline-name nanobananapro
elif [ "$BASE_NAME" = "nanobanana" ]; then
    accelerate launch --num_processes 1 infer_gemini.py \
        --json-path "$JSON_PATH" --save-path "$RESULTS_DIR" \
        --model gemini-2.5-flash-image --baseline-name nanobanana
elif [ "$BASE_NAME" = "nanobanana2" ]; then
    accelerate launch --num_processes 1 infer_gemini.py \
        --json-path "$JSON_PATH" --save-path "$RESULTS_DIR" \
        --model gemini-3.1-flash-image-preview --baseline-name nanobanana2
else
    echo "Unknown baseline: $BASE_NAME"
    exit 1
fi
