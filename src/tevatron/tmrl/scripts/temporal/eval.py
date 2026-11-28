import argparse
import os
from pathlib import Path

from tevatron.tmrl.src.configs import configs
from tevatron.tmrl.src.utils import run

DATA_DIRS = {"temporal_nobel_prize": "tnp", "time_sensitive_qa": "timeqa"}


def main():
    """Evaluate a trained TMRL checkpoint across Matryoshka dimensions."""
    parser = argparse.ArgumentParser(description="TMRL Multi-Dimension Evaluation Pipeline")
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
    parser.add_argument("--lora", action="store_true", help="Load LoRA adapter from output_dir.", default=False)
    parser.add_argument("--eval_batch_size", default=512, type=int)
    parser.add_argument(
        "--matryoshka_dim_list",
        type=int,
        nargs="+",
        help="List of Matryoshka dimensions to evaluate, e.g. --matryoshka_dim_list 64 128 256 512",
    )

    args = parser.parse_args()

    # ==== PATHS ====
    CODE_DIR = Path(__file__).resolve().parents[3]  # src/tevatron
    DATA_ROOT = Path(args.data_root).resolve()
    OUTPUT_ROOT = Path(args.output_root).resolve()
    METHOD_NAME = args.method_name

    data_name = args.data
    exp_name = args.exp_name
    eval_batch_size = args.eval_batch_size

    # ==== MODEL CONFIG ====
    model_name = args.model
    if model_name not in configs:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(configs.keys())}")
    cfg = configs[model_name]

    backbone = cfg["checkpoint"]
    output_dir = OUTPUT_ROOT / data_name / METHOD_NAME / backbone / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)

    lora_eval = f"--lora_name_or_path {output_dir}" if args.lora else ""

    if args.matryoshka_dim_list:
        matryoshka_dim_list = args.matryoshka_dim_list
    else:
        # Default to all truncated dimensions (full dimension is evaluated by train.py)
        matryoshka_dim_list = cfg["matryoshka_dim_list"][:-1]

    ext = "jsonl" if "nobel" in data_name else "parquet"
    dataset_builder = "json" if ext == "jsonl" else "parquet"

    for m in matryoshka_dim_list:
        encode_corpus_cmd = f"""
        python {CODE_DIR}/retriever/driver/encode.py \
            --per_device_eval_batch_size {eval_batch_size} \
            --pooling {cfg['pooling']} \
            --bf16 \
            --normalize \
            --dataset_name {dataset_builder} \
            --dataset_path {DATA_ROOT}/{DATA_DIRS[data_name]}/test/corpus.{ext} \
            --encode_output_path {output_dir}/corpus_emb_{m}.pkl \
            --model_name_or_path {output_dir} \
            {lora_eval} \
            --query_prefix {cfg['query_prefix']} \
            --passage_prefix {cfg['passage_prefix']} \
            --padding_side {cfg['padding_side']} \
            --matryoshka_dim {m}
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
            --encode_output_path {output_dir}/queries_emb_{m}.pkl \
            --query_prefix {cfg['query_prefix']} \
            --passage_prefix {cfg['passage_prefix']} \
            --padding_side {cfg['padding_side']} \
            --matryoshka_dim {m}
        """
        retrieval_cmd = f"""
        set -f && OMP_NUM_THREADS=16 python -m tevatron.retriever.driver.search \
            --query_reps {output_dir}/queries_emb_{m}.pkl \
            --passage_reps {output_dir}/corpus_emb_{m}.pkl \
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
            {output_dir}/rank.trec > {output_dir}/out_{m}.txt
        """
        run([encode_corpus_cmd, encode_query_cmd])
        run([retrieval_cmd])


if __name__ == "__main__":
    main()
