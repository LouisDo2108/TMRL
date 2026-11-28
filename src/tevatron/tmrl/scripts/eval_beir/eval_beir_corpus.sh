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
SHARD_INDEX="${5:-all}"
NUM_SHARDS="${NUM_SHARDS:-8}"

if [[ "${SHARD_INDEX}" == "all" ]]; then
    for ((i = 0; i < NUM_SHARDS; i++)); do
        python "${SCRIPT_DIR}/eval_beir_corpus.py" \
            --model "${MODEL}" \
            --method_name tmrl \
            --data "${DATA}" \
            --output_root "${OUTPUT_ROOT}" \
            --exp_name "${EXP_NAME}" \
            --batch_size "${BATCH_SIZE}" \
            --dataset_number_of_shards "${NUM_SHARDS}" \
            --dataset_shard_index "${i}" \
            --lora
    done
else
    python "${SCRIPT_DIR}/eval_beir_corpus.py" \
        --model "${MODEL}" \
        --method_name tmrl \
        --data "${DATA}" \
        --output_root "${OUTPUT_ROOT}" \
        --exp_name "${EXP_NAME}" \
        --batch_size "${BATCH_SIZE}" \
        --dataset_number_of_shards "${NUM_SHARDS}" \
        --dataset_shard_index "${SHARD_INDEX}" \
        --lora
fi
