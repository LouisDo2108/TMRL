#!/bin/bash
set -euo pipefail

# Run Temporal RAG evaluation for TMRL Contriever on Temporal Nobel Prize (Figures 1 & 5).
# Usage: bash tmrl.sh [dim|all] [qwen8b|qwen32b|deepseek_r1_qwen32b|llama3.3_70b]
# Example: bash tmrl.sh all qwen8b

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAG_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

DIM="${1:-all}"
LLM_CONFIG="${2:-qwen8b}"
MODEL="${MODEL:-contriever}"
DATA_NAME="temporal_nobel_prize"
MODEL_NAME="tmrl"
EXP_NAME="${EXP_NAME:-t_64_alpha_0.1}"
LORA="--lora"
FLASHRAG_CONFIG="${RAG_DIR}/configs/${LLM_CONFIG}.yaml"

if [[ "${DIM}" == "all" ]]; then
    for d in 64 128 256 512 768; do
        bash "${RAG_DIR}/rag.sh" "${MODEL}" "${DATA_NAME}" "${MODEL_NAME}" "${EXP_NAME}" "${LORA}" "${d}" "${FLASHRAG_CONFIG}"
    done
else
    bash "${RAG_DIR}/rag.sh" "${MODEL}" "${DATA_NAME}" "${MODEL_NAME}" "${EXP_NAME}" "${LORA}" "${DIM}" "${FLASHRAG_CONFIG}"
fi
