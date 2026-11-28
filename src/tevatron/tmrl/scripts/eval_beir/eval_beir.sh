#!/bin/bash
set -euo pipefail

# Evaluate semantic preservation on BEIR Natural Questions (NQ) for a trained TMRL checkpoint.
# Usage: bash eval_beir.sh <model> <data> <exp_name> [batch_size]
# Example: bash eval_beir.sh contriever temporal_nobel_prize t_64_alpha_0.1 2048

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL="${1:?Usage: $0 <model> <data> <exp_name> [batch_size]}"
DATA="${2:?Usage: $0 <model> <data> <exp_name> [batch_size]}"
EXP_NAME="${3:?Usage: $0 <model> <data> <exp_name> [batch_size]}"
BATCH_SIZE="${4:-2048}"

bash "${SCRIPT_DIR}/eval_beir_corpus.sh" "${MODEL}" "${DATA}" "${EXP_NAME}" "${BATCH_SIZE}" all
bash "${SCRIPT_DIR}/eval_beir_query.sh" "${MODEL}" "${DATA}" "${EXP_NAME}" "${BATCH_SIZE}"
