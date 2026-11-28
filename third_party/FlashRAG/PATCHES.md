# Vendored FlashRAG

## Upstream

| Remote | URL |
|--------|-----|
| `origin` | https://github.com/LouisDo2108/FlashRAG.git |
| `upstream` | https://github.com/RUC-NLPIR/FlashRAG.git |

**Base commit (working tree vendored):** `1f4302b9f86b632f62c5e8b0d1772862fd5ed7e8`

## Local patches (uncommitted in the fork at vendoring time)

### `flashrag/evaluator/metrics.py` — set-level F1

`F1_Score` is documented and implemented as **set-level** F1: ground-truth answers are joined, answers are normalized, token bags are intersected for precision/recall/F1, and `calculate_metric` averages per-example precision/recall/F1. The upstream token-level implementation is left commented at the bottom of the file.

### `flashrag/retriever/retriever.py` — precomputed query embeddings

`cache_manager` and `rerank_manager` pass through an optional `emb` argument. `DenseRetriever._batch_search` accepts `emb`; when provided, query encoding is skipped and `emb` is passed directly to FAISS `index.search`.

## Dependencies not in requirements.txt

Third-party imports at **module top level** in the transitive closure of these entry modules used by `simple_rag.py` and `index_builder.py`:

`flashrag.evaluator`, `flashrag.generator`, `flashrag.generator.utils`, `flashrag.pipeline`, `flashrag.prompt`, `flashrag.retriever`, `flashrag.retriever.utils`, `flashrag.utils`

Packages **not** listed in the repo root `requirements.txt`:

- `langid`
- `tiktoken`

(Other third-party imports in that closure—e.g. `datasets`, `faiss`, `numpy`, `openai`, `torch`, `tqdm`, `transformers`—are already pinned in `requirements.txt`. Optional metrics such as `rouge` / `pyserini` are imported lazily inside functions and are not required to import these entry modules.)