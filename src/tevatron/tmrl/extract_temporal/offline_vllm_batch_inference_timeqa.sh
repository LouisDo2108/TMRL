#!/bin/bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:512}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export TOKENIZERS_PARALLELISM=0

DATA_ROOT="${DATA_ROOT:-./data}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/augmentation/timeqa}"
INPUT_PATH="${1:-${DATA_ROOT}/timeqa/train/original/train.jsonl}"

mkdir -p "${OUTPUT_DIR}"

python src/tevatron/tmrl/extract_temporal/offline_vllm_batch_inference_timeqa.py \
    --model_name_or_path bert-base-uncased \
    --dataset_name Tevatron/msmarco-passage \
    --dataset_path "${INPUT_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --query_max_len 512 \
    --passage_max_len 512 \
    --per_device_train_batch_size 128 \
    --dataloader_num_workers 0
