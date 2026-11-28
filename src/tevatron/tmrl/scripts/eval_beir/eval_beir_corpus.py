import argparse
import os
from pathlib import Path

from tevatron.tmrl.src.configs import configs
from tevatron.tmrl.src.utils import run


def main():
    """Encode a shard of the BEIR Natural Questions corpus using a trained TMRL checkpoint."""
    parser = argparse.ArgumentParser(description="BEIR NQ Corpus Encoding for TMRL")
    parser.add_argument(
        "--model",
        required=True,
        type=str,
        help="Backbone model key: bge | bgem3 | contriever | gte | gte1.5 | nomic",
    )
    parser.add_argument("--method_name", default="tmrl", type=str)
    parser.add_argument("--exp_name", required=True, type=str)
    parser.add_argument(
        "--data",
        default="temporal_nobel_prize",
        choices=["temporal_nobel_prize", "time_sensitive_qa"],
        help="Dataset the TMRL checkpoint was trained on",
    )
    parser.add_argument(
        "--output_root",
        default=os.environ.get("OUTPUT_ROOT", "./outputs"),
        type=str,
        help="Root directory containing trained checkpoints",
    )
    parser.add_argument("--lora", action="store_true", help="Load LoRA adapter from output_dir.", default=False)
    parser.add_argument("--batch_size", default=2048, type=int)
    parser.add_argument("--dataset_number_of_shards", default=8, type=int)
    parser.add_argument("--dataset_shard_index", default=0, type=int)
    args = parser.parse_args()

    CODE_DIR = Path(__file__).resolve().parents[3]  # src/tevatron
    OUTPUT_ROOT = Path(args.output_root).resolve()

    if args.model not in configs:
        raise ValueError(f"Unknown model: {args.model}. Choose from {list(configs.keys())}")
    cfg = configs[args.model]
    backbone = str(cfg["checkpoint"])

    output_dir = OUTPUT_ROOT / args.data / args.method_name / backbone / args.exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    lora_eval = f"--lora_name_or_path {output_dir}" if args.lora else ""

    encode_corpus_cmd = f"""
    python {CODE_DIR}/retriever/driver/encode.py \
        --per_device_eval_batch_size {args.batch_size} \
        --pooling {cfg['pooling']} \
        --bf16 \
        --normalize \
        --dataset_name Tevatron/beir-corpus \
        --dataset_config nq \
        --encode_output_path {output_dir}/corpus_emb_beir_nq.{args.dataset_shard_index}.pkl \
        --dataset_number_of_shards {args.dataset_number_of_shards} \
        --dataset_shard_index {args.dataset_shard_index} \
        --model_name_or_path {output_dir} \
        {lora_eval} \
        --query_prefix {cfg['query_prefix']} \
        --passage_prefix {cfg['passage_prefix']} \
        --padding_side {cfg['padding_side']} \
        --matryoshka_dim {cfg['matryoshka_dim']}
    """
    run(encode_corpus_cmd)


if __name__ == "__main__":
    main()
