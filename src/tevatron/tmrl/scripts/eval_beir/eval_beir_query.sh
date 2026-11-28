#!/bin/bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs}"

MODEL=$1
DATA=$2
EXP_NAME=$3
BATCH_SIZE="${4:-2048}"

python "${SCRIPT_DIR}/eval_beir_query.py" \
    --model "${MODEL}" \
    --method_name tmrl \
    --data "${DATA}" \
    --output_root "${OUTPUT_ROOT}" \
    --exp_name "${EXP_NAME}" \
    --batch_size "${BATCH_SIZE}" \
    --lora
