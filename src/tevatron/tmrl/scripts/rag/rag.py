import argparse
import os
from pathlib import Path

from tevatron.tmrl.src.configs import configs
from tevatron.tmrl.src.utils import run

DATA_DIRS = {"temporal_nobel_prize": "tnp", "time_sensitive_qa": "timeqa"}


def main():
    """Build FAISS index from precomputed TMRL embeddings and run Temporal RAG."""
    parser = argparse.ArgumentParser(description="TMRL Temporal RAG Evaluation Pipeline")
    parser.add_argument(
        "--model",
        required=True,
        type=str,
        help="Backbone model key: bge | bgem3 | contriever | gte | gte1.5 | nomic",
    )
    parser.add_argument("--model_name", default="tmrl", type=str)
    parser.add_argument("--flashrag_config", required=True, type=str)
    parser.add_argument("--exp_name", required=True, type=str)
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
        help="Root directory containing trained checkpoints and precomputed embeddings",
    )
    parser.add_argument("--lora", action="store_true", help="Use LoRA checkpoint.", default=False)
    parser.add_argument("--matryoshka_dim", type=int, default=-1)

    args = parser.parse_args()

    SCRIPT_DIR = Path(__file__).resolve().parent
    DATA_ROOT = Path(args.data_root).resolve()
    OUTPUT_ROOT = Path(args.output_root).resolve()
    FLASHRAG_CONFIG = Path(args.flashrag_config).resolve()

    if args.model not in configs:
        raise ValueError(f"Unknown model: {args.model}. Choose from {list(configs.keys())}")
    cfg = configs[args.model]
    backbone = cfg["checkpoint"]

    matryoshka_dim = cfg["matryoshka_dim"] if args.matryoshka_dim == -1 else args.matryoshka_dim
    checkpoint_dir = OUTPUT_ROOT / args.data / args.model_name / backbone / args.exp_name
    output_dir = checkpoint_dir / f"rag_{FLASHRAG_CONFIG.stem}_{matryoshka_dim}"
    output_dir.mkdir(parents=True, exist_ok=True)

    ext = "jsonl" if "nobel" in args.data else "parquet"
    dataset_builder = "json" if ext == "jsonl" else "parquet"
    lora_eval = f"--lora_name_or_path {checkpoint_dir}" if args.lora else ""

    index_cmd = f"""
    python {SCRIPT_DIR}/index_builder.py \
        --per_device_eval_batch_size 512 \
        --query_max_len 512 \
        --pooling {cfg['pooling']} \
        --bf16 \
        --normalize \
        --attn_implementation sdpa \
        --corpus_path {DATA_ROOT}/{DATA_DIRS[args.data]}/test/corpus.{ext} \
        --save_dir {output_dir} \
        --model_name_or_path {checkpoint_dir} \
        {lora_eval} \
        --passage_prefix {cfg['passage_prefix']} \
        --embedding_path {checkpoint_dir}/corpus_emb_{matryoshka_dim}.pkl
    """

    rag_cmd = f"""
    python {SCRIPT_DIR}/simple_rag.py \
        --flashrag_config_yaml_path {FLASHRAG_CONFIG} \
        --per_device_eval_batch_size 512 \
        --query_max_len 512 \
        --pooling {cfg['pooling']} \
        --bf16 \
        --normalize \
        --attn_implementation sdpa \
        --encode_is_query \
        --output_dir {output_dir} \
        --dataset_name {dataset_builder} \
        --corpus_path {DATA_ROOT}/{DATA_DIRS[args.data]}/test/corpus.{ext} \
        --dataset_path {DATA_ROOT}/{DATA_DIRS[args.data]}/test/query.{ext} \
        --model_name_or_path {checkpoint_dir} \
        {lora_eval} \
        --encode_output_path {checkpoint_dir}/queries_emb_{matryoshka_dim}.pkl \
        --overwrite_output_dir \
        --query_prefix {cfg['query_prefix']}
    """

    run([index_cmd])
    run([rag_cmd])


if __name__ == "__main__":
    main()
