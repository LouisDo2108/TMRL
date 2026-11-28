# Efficient Temporal-aware Matryoshka Adaptation for Temporal Information Retrieval

Official code release for **Efficient Temporal-aware Matryoshka Adaptation for Temporal Information Retrieval** (EMNLP 2026).

TMRL adapts encoder-only text embedding models with a dedicated temporal Matryoshka subspace for temporal information retrieval (TIR) and temporal RAG while preserving general semantic retrieval performance. This repository is built on [Tevatron](https://github.com/texttron/tevatron) with a vendored, patched [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG) under `third_party/FlashRAG/`.

## Installation

Create a fresh Python 3.10+ environment (e.g., with Conda/Mamba or `venv`), then install PyTorch, FAISS, dependencies, and the local packages:

```bash
conda create -n tmrl python=3.11 -y
conda activate tmrl

# 1. Install PyTorch (CUDA 12.8 used in our experiments) and FAISS
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
conda install -c pytorch -c nvidia faiss-gpu=1.11.0 -y   # or: pip install faiss-cpu

# 2. Install Python dependencies and editable packages
pip install -r requirements.txt
pip install -e .
pip install -e third_party/FlashRAG
```

> **Note:** `pyserini` requires Java 21 (`openjdk=21`) for `trec_eval`. If not already installed on your system, run `conda install -c conda-forge openjdk=21 -y`.

## Data Setup

Download the preprocessed TNP and TimeQA datasets from Hugging Face ([`LouisDo2108/TMRL-data`](https://huggingface.co/datasets/LouisDo2108/TMRL-data)) into `./data`:

```bash
python scripts/download_data.py --data_root ./data
```

Expected layout and file characteristics under `DATA_ROOT` (defaults to `./data`, configurable via `DATA_ROOT` env var or `--data_root`):

> **Schema note:** Training/dev JSONLs follow Tevatron's convention with reversed roles for temporal contrastive learning: `query` holds the **passage** (with extracted `temporal` spans in augmented splits), while `positive_passages` / `negative_passages` hold **positive/negative temporal queries** (with `temporal`, `temporal_query_type`, and `allen_relation`). Test files use standard retrieval roles.

| File | Rows | Schema / Format | Role |
|---|---|---|---|
| `tnp/train/train.jsonl` | 11,693 | `query_id`, `query`, `temporal`, `positive_passages`, `negative_passages` | **TMRL augmented TNP training set** (single-temporal-expression passages + LLM-augmented queries) |
| `tnp/train/original/dev.jsonl` | 165 | `query_id`, `query`, `positive_passages`, `negative_passages` | **TNP dev set** for checkpoint selection (`--eval`) |
| `tnp/train/original/train.jsonl` | 8,060 | `query_id`, `query`, `positive_passages`, `negative_passages` | Original TNP training set (input to `extract_temporal/` augmentation) |
| `tnp/test/corpus.jsonl` | 989 | `docid`, `text` | **TNP test corpus** (unfiltered Nobel Prize passages) |
| `tnp/test/query.jsonl` | 3,244 | `query_id`, `query`, `answers`, `positive_passages`, `negative_passages` | **TNP test queries** with gold answers (retrieval + Temporal RAG) |
| `tnp/test/qrel.txt` | 13,110 | TREC qrel (`qid 0 docid rel`) | **TNP test qrels** for `trec_eval` |
| `timeqa/train/train.jsonl` | 8,149 | `query_id`, `query`, `temporal`, `positive_passages`, `negative_passages` | **TMRL augmented TimeQA training set** (single-temporal-expression Wikipedia passages + LLM-augmented queries) |
| `timeqa/train/original/dev.jsonl` | 826 | `query_id`, `query`, `positive_passages` | **TimeQA dev set** for checkpoint selection (`--eval`) |
| `timeqa/train/original/train.jsonl` | 9,166 | `query_id`, `query`, `positive_passages` | Original TimeQA training set (input to `extract_temporal/` augmentation) |
| `timeqa/train/modified_train.jsonl` | 5,143 | `query_id`, `query`, `positive_passages` | Filtered original TimeQA training set (matching augmented Wikipedia IDs) |
| `timeqa/test/corpus.parquet` | 109,182 | `docid`, `wiki_id`, `text` | **TimeQA test corpus** (chunked Wikipedia passages) |
| `timeqa/test/query.parquet` | 5,167 | `query_id`, `query`, `answers` | **TimeQA test queries** with gold answers (retrieval + Temporal RAG) |
| `timeqa/test/qrel.txt` | 5,247 | TREC qrel (`qid 0 docid rel`) | **TimeQA test qrels** for `trec_eval` |

All scripts read `DATA_ROOT` (default `./data`) and write checkpoints, embeddings, and metrics under `OUTPUT_ROOT` (default `./outputs`).

## Reproducing TMRL Main Results

All experiments were conducted on a single NVIDIA A100 80GB GPU. Supported backbones (`--model`): `contriever`, `bge`, `gte`, `gte1.5`, `bgem3`, `nomic`.

### 1. Temporal Retrieval on TNP (Figure 4)

Train and evaluate TMRL across all Matryoshka dimensions (`64, 128, 256, 512, 768`, plus `1024` for `bgem3`) using the hyperparameters from Tables 18 & 19:

```bash
# Single backbone (e.g., contriever)
bash src/tevatron/tmrl/scripts/temporal/tnp/train_tmrl.sh contriever

# Or all 6 backbones sequentially
bash src/tevatron/tmrl/scripts/temporal/tnp/train_tmrl.sh all
```

### 2. Temporal Retrieval on TimeQA (Figure 8)

```bash
# Single backbone (e.g., contriever)
bash src/tevatron/tmrl/scripts/temporal/timeqa/train_tmrl.sh contriever

# Or all 6 backbones sequentially
bash src/tevatron/tmrl/scripts/temporal/timeqa/train_tmrl.sh all
```

Each run saves the best checkpoint, encoded corpus/query embeddings (`corpus_emb_<dim>.pkl`, `queries_emb_<dim>.pkl`), and TREC evaluation metrics (`out_<dim>.txt` containing `ndcg_cut_10` and `recall_100`) under:

```text
${OUTPUT_ROOT}/{temporal_nobel_prize|time_sensitive_qa}/tmrl/<hf_checkpoint>/<exp_name>/
```

Default `<exp_name>` values created by the launchers above:
- **TNP:** `t_64_alpha_0.1` (`contriever`, `gte`), `t_64_alpha_0.25` (`gte1.5`), `t_128_alpha_0.1` (`bge`, `bgem3`, `nomic`)
- **TimeQA:** `t_128_alpha_0.1` (`contriever`, `gte1.5`, `bgem3`, `nomic`), `t_128_alpha_0.25` (`bge`), `t_64_alpha_0.1_no_filter` (`gte`)

### 3. Semantic Preservation on BEIR NQ (Figures 4 & 8)

Evaluate a trained TMRL checkpoint on BEIR Natural Questions (full embedding dimension):

```bash
# Usage: bash src/tevatron/tmrl/scripts/eval_beir/eval_beir.sh <model> <data> <exp_name> [batch_size]
bash src/tevatron/tmrl/scripts/eval_beir/eval_beir.sh contriever temporal_nobel_prize t_64_alpha_0.1 2048
bash src/tevatron/tmrl/scripts/eval_beir/eval_beir.sh contriever time_sensitive_qa t_128_alpha_0.1 2048
```

Results are written to `${OUTPUT_ROOT}/<data>/tmrl/<hf_checkpoint>/<exp_name>/out_beir_nq.txt`.

### 4. Temporal RAG on TNP (Figures 1 & 5) and TimeQA (Figure 7)

After running training/evaluation above (which produces `corpus_emb_<dim>.pkl` and `queries_emb_<dim>.pkl`), run downstream Temporal RAG with vLLM + vendored FlashRAG:

```bash
# TNP with Qwen3-8B across all Matryoshka dimensions (Figure 5)
bash src/tevatron/tmrl/scripts/rag/tnp/tmrl.sh all qwen8b

# TNP LLM scaling at d=768 (Figure 1)
for cfg in qwen8b qwen32b deepseek_r1_qwen32b llama3.3_70b; do
    bash src/tevatron/tmrl/scripts/rag/tnp/tmrl.sh 768 "${cfg}"
done

# TimeQA with Qwen3-8B across all Matryoshka dimensions (Figure 7)
bash src/tevatron/tmrl/scripts/rag/timeqa/tmrl.sh all qwen8b
```

Generator configs live in `src/tevatron/tmrl/scripts/rag/configs/` and match Appendix D.4.

### 5. Temporal Contrastive Data Augmentation (Section 3.3 / Appendix D.5)

To regenerate augmented positive/negative temporal queries from the original training sets using `Qwen/Qwen3-4B-Thinking-2507`:

```bash
bash src/tevatron/tmrl/extract_temporal/offline_vllm_batch_inference_tnp.sh
bash src/tevatron/tmrl/extract_temporal/offline_vllm_batch_inference_timeqa.sh
```

## Acknowledgments

This repository builds on [Tevatron](https://github.com/texttron/tevatron) (Apache-2.0) and [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG) (MIT; vendored under `third_party/FlashRAG/`, see [PATCHES.md](third_party/FlashRAG/PATCHES.md)).

## Citation

```bibtex
@inproceedings{huynh2026tmrl,
  title     = {Efficient Temporal-aware Matryoshka Adaptation for Temporal Information Retrieval},
  author    = {Huynh, Tuan-Luc and Wang, Weiqing and Vu, Thuy-Trang and Le, Trung and Ga{\v{s}}evi{\'c}, Dragan and Li, Yuan-Fang and Do, Thanh-Toan},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  year      = {2026},
}
```
