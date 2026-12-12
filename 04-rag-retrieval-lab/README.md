# RAG from Scratch Lab (`04-rag-retrieval-lab`)

*[Türkçe Dokümantasyon için tıklayın (README_TR.md)](./README_TR.md)*

A minimal experimental laboratory built to learn and test the core components of a **Retrieval-Augmented Generation (RAG)** pipeline from scratch through isolated modules—without relying on high-level frameworks like LangChain or ChromaDB.

---

## Project Structure

```text
04-rag-retrieval-lab/
├── markdown_chunker.py     # SHA-256 hash verification + structure-aware Markdown chunker
├── bm25_sparse.py          # From-scratch BM25 sparse retrieval engine
├── dense_ve_rrf.py         # NumPy cosine similarity + Reciprocal Rank Fusion (RRF) merger
├── reranker_ve_metrik.py   # Reranking logic + Recall@K and MRR evaluation metrics
├── test_not.md             # Sample Markdown file for chunking tests
├── notes.md                # Summary study notes covering all RAG concepts learned
├── README.md               # English project documentation
└── README_TR.md            # Turkish project documentation
```

## Module Overview

1. **`markdown_chunker.py`**: Computes the SHA-256 fingerprint of `.md` files and splits documents into chunks while preserving `#`, `##` header hierarchies and preventing fenced code blocks (` ``` `) from being split mid-block.
2. **`bm25_sparse.py`**: Implements TF-IDF-based BM25 scoring from scratch without external search libraries, capturing exact keyword matches for function names and technical terms.
3. **`dense_ve_rrf.py`**: Computes dense vector similarity via NumPy cosine similarity and merges dense results with BM25 rankings using the Reciprocal Rank Fusion (RRF) formula for hybrid retrieval.
4. **`reranker_ve_metrik.py`**: Re-scores candidate chunks returned by RRF (reranking) and evaluates retrieval quality across test queries using Recall@K and MRR (Mean Reciprocal Rank) metrics.

## Setup & Execution

### 1. Environment & Dependencies

```bash
# Create and activate a virtual environment (Linux/macOS)
python3 -m venv .venv-rag
source .venv-rag/bin/activate  # On Windows: .venv-rag\Scripts\activate

# Install the only external dependency (required for dense_ve_rrf.py)
pip install numpy
```

### 2. Running the Modules

Run each module sequentially to observe the outputs of every pipeline stage:

```bash
python markdown_chunker.py
python bm25_sparse.py
python dense_ve_rrf.py
python reranker_ve_metrik.py
```

## Repository & License

- **Main Repository:** `ferenyilmaz13/deep-learning-lab`
- **License:** MIT License
