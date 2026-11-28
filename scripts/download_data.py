"""Download the TMRL datasets (TNP and TimeQA) from Hugging Face Hub."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description="Download TMRL TNP and TimeQA datasets from Hugging Face.")
    parser.add_argument(
        "--repo_id",
        type=str,
        default="LouisDo2108/TMRL-data",
        help="Hugging Face dataset repository ID.",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="./data",
        help="Local directory where tnp/ and timeqa/ will be downloaded.",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    data_root.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(data_root),
    )
    print(f"Downloaded dataset to {data_root}")


if __name__ == "__main__":
    main()
