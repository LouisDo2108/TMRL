import argparse
import os
from pathlib import Path

from tevatron.tmrl.src.configs import configs
from tevatron.tmrl.src.utils import run

DATA_DIRS = {"temporal_nobel_prize": "tnp", "time_sensitive_qa": "timeqa"}


def main():
    """Main entry for TMRL temporal retriever training and full-dimension evaluation."""
    parser = argparse.ArgumentParser(description="TMRL Temporal Retriever Training Pipeline")
    parser.add_argument(
        "--model",
        required=True,
        type=str,
        help="Backbone model key: bge | bgem3 | contriever | gte | gte1.5 | nomic",
    )
    parser.add_argument("--method_name", default="tmrl", type=str)
    parser.add_argument("--exp_name", default="dev", type=str)
    parser.add_argument(
        "--data",
        default="temporal_nobel_prize",
        choices=["temporal_nobel_prize", "time_sensitive_qa"],
        help="Dataset name",
    )
    parser.add_argument(
        "--data_root",
        default=os.environ.get("DATA_ROOT", "./data"),
        type=str,
        help="Root directory containing tnp/ and timeqa/ subdirectories",
    )
    parser.add_argument(
        "--output_root",
        default=os.environ.get("OUTPUT_ROOT", "./outputs"),
        type=str,
        help="Root directory for checkpoints and evaluation outputs",
    )
    parser.add_argument(
        "--enhanced_temporal",
        action="store_true",
        help="Train on the augmented temporal training dataset.",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Evaluate on dev set and select best checkpoint.",
        default=False,
    )
    parser.add_argument("--lora", action="store_true", help="Use LoRA for training.", default=False)
    parser.add_argument("--lora_r", default=4, type=int)
    parser.add_argument("--lora_alpha", default=4, type=int)

    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--batch_size", default=256, type=int)
    parser.add_argument("--eval_batch_size", default=512, type=int)
    parser.add_argument("--epoch", default=5, type=int)
    parser.add_argument("--gradient_accumulation_steps", default=1, type=int)
    parser.add_argument("--wandb", action="store_true", default=False)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=False)
    parser.add_argument("--num_neg", default=4, type=int)
    parser.add_argument("--qt", default=0.0, type=float)
    parser.add_argument("--pt", default=0.0, type=float)
    parser.add_argument("--qt_recon", default=0.0, type=float)
    parser.add_argument("--pt_recon", default=0.0, type=float)
    parser.add_argument("--temporal_dim", default=64, type=int)
    parser.add_argument("--max_temporal_length", default=16, type=int)
    parser.add_argument("--temporal", action="store_true", default=False)
    parser.add_argument("--temporal_reconstruction", action="store_true", default=False)
    parser.add_argument("--filter_false_negatives", action="store_true", default=False)
    parser.add_argument("--kl_loss", action="store_true", default=False)
    parser.add_argument("--add_cls", action="store_true", default=False)
    parser.add_argument("--detach_temporal", action="store_true", default=False)
    parser.add_argument("--distillation", default=0.0, type=float)
    parser.add_argument("--l2_reg", default=0.0, type=float)
    parser.add_argument("--cka_reg", default=0.0, type=float)
    parser.add_argument("--use_residual", action="store_true", default=False)
    parser.add_argument(
        "--matryoshka_dim_list",
        type=int,
        nargs="+",
        help="List of Matryoshka dimensions, e.g. --matryoshka_dim_list 64 128 256 512 768",
    )
    parser.add_argument("--matryoshka_dim", type=int, default=None)

    args = parser.parse_args()

    # ==== PATHS ====
    CODE_DIR = Path(__file__).resolve().parents[3]  # src/tevatron
    DATA_ROOT = Path(args.data_root).resolve()
    OUTPUT_ROOT = Path(args.output_root).resolve()
    METHOD_NAME = args.method_name

    data_name = args.data
    exp_name = args.exp_name

    # ==== ARGUMENTS ====
    batch_size = args.batch_size
    eval_batch_size = args.eval_batch_size
    epoch = args.epoch if "nomic" not in args.model else 1  # Nomic is trained for 1 epoch
    grad_accum = args.gradient_accumulation_steps
    grad_ckpt = "--gradient_checkpointing" if args.gradient_checkpointing else ""
    wandb = "wandb" if args.wandb else "none"

    # ==== MODEL CONFIG ====
    model_name = args.model
    if model_name not in configs:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(configs.keys())}")
    cfg = configs[model_name]

    backbone = cfg["checkpoint"]
    output_dir = OUTPUT_ROOT / data_name / METHOD_NAME / backbone / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)

    lora_train = ""
    lora_eval = ""
    if args.lora:
        lora_train = f"--lora --lora_r {args.lora_r} --lora_alpha {args.lora_alpha} --lora_target_modules all-linear"
        lora_eval = f"--lora_name_or_path {output_dir}"

    num_neg = args.num_neg + 1
    filter_false_negatives = "--filter_false_negatives" if args.filter_false_negatives else ""
    temporal = "--temporal" if args.temporal else ""
    temporal_reconstruction = "--temporal_reconstruction" if args.temporal_reconstruction else ""

    if not args.matryoshka_dim_list:
        matryoshka_dim_list_str = " ".join(str(x) for x in cfg["matryoshka_dim_list"])
    else:
        matryoshka_dim_list_str = " ".join(str(x) for x in args.matryoshka_dim_list)

    matryoshka_dim = str(args.matryoshka_dim) if args.matryoshka_dim is not None else str(cfg["matryoshka_dim"])

    if data_name == "temporal_nobel_prize":
        if args.enhanced_temporal:
            dataset_path = f"{DATA_ROOT}/tnp/train/train.jsonl"
        else:
            dataset_path = f"{DATA_ROOT}/tnp/train/original/train.jsonl"
    else:
        if args.enhanced_temporal:
            dataset_path = f"{DATA_ROOT}/timeqa/train/train.jsonl"
        else:
            dataset_path = f"{DATA_ROOT}/timeqa/train/modified_train.jsonl"

    BEST_MODEL_METRIC = f"eval_recall@1_{cfg['matryoshka_dim']}"

    if args.eval:
        if data_name == "temporal_nobel_prize":
            eval_dataset_path = f"--eval_dataset_path {DATA_ROOT}/tnp/train/original/dev.jsonl --eval_on_start True --metric_for_best_model {BEST_MODEL_METRIC}"
        else:
            eval_dataset_path = f"--eval_dataset_path {DATA_ROOT}/timeqa/train/original/dev.jsonl --eval_on_start True --metric_for_best_model {BEST_MODEL_METRIC}"
    else:
        eval_dataset_path = "--save_strategy epoch --load_best_model_at_end False"

    add_cls = "--add_cls" if args.add_cls else ""
    use_residual = "--use_residual" if args.use_residual else ""
    detach_temporal = "--detach_temporal" if args.detach_temporal else ""
    kl_loss = "--kl_loss" if args.kl_loss else ""
    enhanced_temporal = "--enhanced_temporal" if args.enhanced_temporal else ""

    # ==== COMMANDS ====
    train_cmd = f"""
    ulimit -n 8192 && \
    python {CODE_DIR}/tmrl/src/train.py \
        --do_train \
        --pooling {cfg['pooling']} \
        --bf16 \
        {cfg['normalize']} \
        --train_group_size {num_neg} \
        --per_device_train_batch_size {batch_size} \
        --per_device_eval_batch_size {eval_batch_size} \
        --learning_rate {args.lr} \
        --temperature {cfg['temperature']} \
        --num_train_epochs {epoch} \
        --gradient_accumulation_steps {grad_accum} \
        {lora_train} \
        --dataset_name json \
        --dataset_path {dataset_path} \
        {eval_dataset_path} \
        --model_name_or_path {backbone} \
        --run_name {backbone}_{exp_name} \
        --method_name {METHOD_NAME} \
        --output_dir {output_dir} \
        --report_to {wandb} \
        --query_prefix {cfg['query_prefix']} \
        --passage_prefix {cfg['passage_prefix']} \
        --padding_side {cfg['padding_side']} \
        --matryoshka_dim {matryoshka_dim} \
        {kl_loss} \
        {grad_ckpt} \
        {enhanced_temporal} \
        {temporal} \
        {temporal_reconstruction} \
        --temporal_dim {args.temporal_dim} \
        --pt {args.pt} \
        --qt {args.qt} \
        --pt_recon {args.pt_recon} \
        --qt_recon {args.qt_recon} \
        {filter_false_negatives} \
        {add_cls} \
        {detach_temporal} \
        --distillation {args.distillation} \
        --l2_reg {args.l2_reg} \
        --cka_reg {args.cka_reg} \
        {use_residual} \
        --matryoshka_dim_list {matryoshka_dim_list_str}
    """

    ext = "jsonl" if "nobel" in data_name else "parquet"
    dataset_builder = "json" if ext == "jsonl" else "parquet"

    encode_corpus_cmd = f"""
    python {CODE_DIR}/retriever/driver/encode.py \
        --per_device_eval_batch_size {eval_batch_size} \
        --pooling {cfg['pooling']} \
        --bf16 \
        --normalize \
        --dataset_name {dataset_builder} \
        --dataset_path {DATA_ROOT}/{DATA_DIRS[data_name]}/test/corpus.{ext} \
        --encode_output_path {output_dir}/corpus_emb_{matryoshka_dim}.pkl \
        --model_name_or_path {output_dir} \
        {lora_eval} \
        --query_prefix {cfg['query_prefix']} \
        --passage_prefix {cfg['passage_prefix']} \
        --padding_side {cfg['padding_side']} \
        --matryoshka_dim {matryoshka_dim}
    """

    encode_query_cmd = f"""
    python {CODE_DIR}/retriever/driver/encode.py \
        --per_device_eval_batch_size {eval_batch_size} \
        --pooling {cfg['pooling']} \
        --bf16 \
        --normalize \
        --encode_is_query \
        --dataset_name {dataset_builder} \
        --dataset_path {DATA_ROOT}/{DATA_DIRS[data_name]}/test/query.{ext} \
        --model_name_or_path {output_dir} \
        {lora_eval} \
        --encode_output_path {output_dir}/queries_emb_{matryoshka_dim}.pkl \
        --query_prefix {cfg['query_prefix']} \
        --passage_prefix {cfg['passage_prefix']} \
        --padding_side {cfg['padding_side']} \
        --matryoshka_dim {matryoshka_dim}
    """

    retrieval_cmd = f"""
    set -f && OMP_NUM_THREADS=16 python -m tevatron.retriever.driver.search \
        --query_reps {output_dir}/queries_emb_{matryoshka_dim}.pkl \
        --passage_reps {output_dir}/corpus_emb_{matryoshka_dim}.pkl \
        --depth 100 \
        --batch_size 2048 \
        --save_text \
        --save_ranking_to {output_dir}/rank.txt

    && python -m tevatron.utils.format.convert_result_to_trec \
        --input {output_dir}/rank.txt \
        --output {output_dir}/rank.trec

    && python -m pyserini.eval.trec_eval -c \
        -m recall.10,100 -m ndcg_cut.10 -M 100 \
        {DATA_ROOT}/{DATA_DIRS[data_name]}/test/qrel.txt \
        {output_dir}/rank.trec > {output_dir}/out_{matryoshka_dim}.txt
    """

    # ==== EXECUTION ====
    run([train_cmd])
    run([encode_corpus_cmd, encode_query_cmd])
    run([retrieval_cmd])


if __name__ == "__main__":
    main()
