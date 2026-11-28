#!/bin/bash
set -euo pipefail

# Train and evaluate TMRL on TimeQA using Table 19 hyperparameters.
# Usage: bash train_tmrl.sh [contriever|bge|gte|gte1.5|bgem3|nomic|all]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_MODEL="${1:-contriever}"

DATA="time_sensitive_qa"
BATCH_SIZE="${BATCH_SIZE:-256}"
DISTILLATION=0.1
CKA_REG=0.1
DETACH_TEMPORAL="--detach_temporal"
TEMPORAL="--temporal"
METHOD_NAME="tmrl"
ENHANCED_TEMPORAL="--enhanced_temporal"

run_model() {
    local model=$1
    local qt pt temporal_dim add_cls grad_ckpt filter_fn exp_name

    case "${model}" in
        contriever)
            qt=0.1; pt=0.1; temporal_dim=128; add_cls=""; grad_ckpt=""
            filter_fn="--filter_false_negatives"
            exp_name="t_${temporal_dim}_alpha_${qt}"
            ;;
        bge)
            qt=0.25; pt=0.25; temporal_dim=128; add_cls="--add_cls"; grad_ckpt=""
            filter_fn="--filter_false_negatives"
            exp_name="t_${temporal_dim}_alpha_${qt}"
            ;;
        gte)
            qt=0.1; pt=0.1; temporal_dim=64; add_cls=""; grad_ckpt=""
            filter_fn=""
            exp_name="t_${temporal_dim}_alpha_${qt}_no_filter"
            ;;
        gte1.5)
            qt=0.1; pt=0.1; temporal_dim=128; add_cls="--add_cls"; grad_ckpt="--gradient_checkpointing"
            filter_fn="--filter_false_negatives"
            exp_name="t_${temporal_dim}_alpha_${qt}"
            ;;
        bgem3)
            qt=0.1; pt=0.1; temporal_dim=128; add_cls="--add_cls"; grad_ckpt="--gradient_checkpointing"
            filter_fn="--filter_false_negatives"
            exp_name="t_${temporal_dim}_alpha_${qt}"
            ;;
        nomic)
            qt=0.1; pt=0.1; temporal_dim=128; add_cls=""; grad_ckpt=""
            filter_fn="--filter_false_negatives"
            exp_name="t_${temporal_dim}_alpha_${qt}"
            ;;
        *)
            echo "Unknown model: ${model}. Choose from: contriever, bge, gte, gte1.5, bgem3, nomic, all" >&2
            exit 1
            ;;
    esac

    bash "${SCRIPT_DIR}/../train.sh" \
        "${model}" "${DATA}" "${exp_name}" "${BATCH_SIZE}" \
        "${qt}" "${pt}" "${DISTILLATION}" "${CKA_REG}" \
        "${DETACH_TEMPORAL}" "${TEMPORAL}" "${filter_fn}" \
        "${grad_ckpt}" "${add_cls}" "${temporal_dim}" "${METHOD_NAME}" "${ENHANCED_TEMPORAL}"
}

if [[ "${TARGET_MODEL}" == "all" ]]; then
    for m in contriever bge gte gte1.5 bgem3 nomic; do
        run_model "${m}"
    done
else
    run_model "${TARGET_MODEL}"
fi
