#!/bin/bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-./data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs}"

MODEL=$1
DATA=$2
EXP_NAME=$3
BATCH_SIZE=$4
QT=$5
PT=$6
DISTILLATION=$7
CKA_REG=$8
DETACH_TEMPORAL=$9
TEMPORAL=${10}
FILTER_FALSE_NEGATIVES=${11}
GRADIENT_CHECKPOINTING=${12}
ADD_CLS=${13}
TEMPORAL_DIM=${14}
METHOD_NAME=${15}
ENHANCED_TEMPORAL=${16}

echo "Running TMRL: model=${MODEL} data=${DATA} exp=${EXP_NAME} t=${TEMPORAL_DIM} alpha=${QT} beta=${DISTILLATION} gamma=${CKA_REG}"

python "${SCRIPT_DIR}/train.py" \
    --model "${MODEL}" \
    --method_name "${METHOD_NAME}" \
    --data "${DATA}" \
    --data_root "${DATA_ROOT}" \
    --output_root "${OUTPUT_ROOT}" \
    --exp_name "${EXP_NAME}" \
    --batch_size "${BATCH_SIZE}" \
    --eval \
    --lora \
    ${ENHANCED_TEMPORAL} \
    --pt "${PT}" \
    --qt "${QT}" \
    --distillation "${DISTILLATION}" \
    --cka_reg "${CKA_REG}" \
    --temporal_dim "${TEMPORAL_DIM:-64}" \
    ${DETACH_TEMPORAL} \
    ${TEMPORAL} \
    ${FILTER_FALSE_NEGATIVES} \
    ${GRADIENT_CHECKPOINTING} \
    ${ADD_CLS}

python "${SCRIPT_DIR}/eval.py" \
    --model "${MODEL}" \
    --method_name "${METHOD_NAME}" \
    --data "${DATA}" \
    --data_root "${DATA_ROOT}" \
    --output_root "${OUTPUT_ROOT}" \
    --exp_name "${EXP_NAME}" \
    --lora
