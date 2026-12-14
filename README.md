# Local Hybrid RAG Q&A Agent

A 100% local Retrieval-Augmented Generation (RAG) question-answering system built with **LangChain v1**, **Ollama**, and **ChromaDB**. It ingests `.pdf`, `.txt`, and `.md` files and answers questions strictly from retrieved context without external API calls.

## Architecture & Retrieval Pipeline
1. **Multi-Format Ingestion:** Parses PDFs via `pypdf` alongside Markdown and plain-text files, tagging every chunk with its source title (`[title]`) for contextual grounding.
2. **Hybrid Search (Dense + Sparse):** Combines semantic similarity search (`Chroma` + `nomic-embed-text`) with exact keyword matching (`BM25Retriever`).
3. **Small-to-Big Window Expansion:** Indexes 400-character child chunks for high retrieval precision, then expands top matches with adjacent neighbor chunks (`idx - 1`, `idx`, `idx + 1`) so split tables and multi-line profiles stay intact.
4. **Grounded Generation:** Uses `qwen3:4b-instruct` (`temperature=0`, `num_ctx=8192`) with strict abstention prompting to eliminate hallucinations.

## Benchmark Results (20-Question Evaluation Suite)
Automated evaluation via `evaluate_rag.py` across 20 multi-document factual and unanswerable queries:

| Pipeline Iteration | Answerable Accuracy | RAG Faithfulness & Refusal | Key Change |
| :--- | :---: | :---: | :--- |
| **Baseline** (`500` char, Vector-only) | 62.5% | 75.0% | Standard `k=7` semantic search |
| **Upgraded** (`400` char, Hybrid + Window) | **88.5%** | **92.5%** | Added BM25 hybrid search, `[title]` headers & neighbor expansion |

## Quick Start

### 1. Prerequisites
Install [Ollama](https://ollama.com/) and pull the local models:
```bash
ollama pull qwen3:4b-instruct
ollama pull nomic-embed-text