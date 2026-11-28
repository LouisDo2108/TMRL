#!/bin/bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:512}"
export VLLM_USE_V1="${VLLM_USE_V1:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-./data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs}"

MODEL=$1
DATA_NAME=$2
MODEL_NAME=$3
EXP_NAME=$4
LORA=$5
MATRYOSHKA_DIM=$6
FLASHRAG_CONFIG=$7

echo "Running Temporal RAG: model=${MODEL} data=${DATA_NAME} exp=${EXP_NAME} dim=${MATRYOSHKA_DIM} config=${FLASHRAG_CONFIG}"

python "${SCRIPT_DIR}/rag.py" \
    --model "${MODEL}" \
    --model_name "${MODEL_NAME}" \
    --exp_name "${EXP_NAME}" \
    --data "${DATA_NAME}" \
    --data_root "${DATA_ROOT}" \
    --output_root "${OUTPUT_ROOT}" \
    --matryoshka_dim "${MATRYOSHKA_DIM}" \
    --flashrag_config "${FLASHRAG_CONFIG}" \
    ${LORA}
