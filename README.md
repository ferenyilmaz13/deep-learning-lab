# Deep Learning & LLM Lab

*[Türkçe Dokümantasyon için tıklayın (README_TR.md)](./README_TR.md)*

A structured engineering archive and hands-on laboratory covering end-to-end Deep Learning and Large Language Model (LLM) fundamentals—built from scratch without relying on high-level abstractions. This repository consolidates four progressive stages ranging from raw matrix calculus to transformer architectures, parameter-efficient fine-tuning, alignment, and hybrid retrieval systems.

---

## Repository Architecture

| Module | Core Focus | Technologies | Key Implementations |
| :--- | :--- | :--- | :--- |
| **[`01-numpy-nn-from-scratch`](./01-numpy-nn-from-scratch)** | Mathematical Foundations & Backpropagation | Python, NumPy | Manual forward/backward pass, Linear & ReLU layers, MSE loss, SGD & Adam optimizers |
| **[`02-pytorch-mini-gpt`](./02-pytorch-mini-gpt)** | Transformer Decoder Architecture | PyTorch | Character-level autoregressive LLM, Scaled Dot-Product Self-Attention, Causal Masking, Multi-Head Attention |
| **[`03-llm-finetuning-alignment`](./03-llm-finetuning-alignment)** | PEFT, Quantization & Alignment | PyTorch | LoRA from scratch, 4-bit NF4 Double Quantization (QLoRA), Supervised Fine-Tuning (SFT), Direct Preference Optimization (DPO) |
| **[`04-rag-retrieval-lab`](./04-rag-retrieval-lab)** | Retrieval-Augmented Generation | Python, IR Metrics | Markdown-aware chunking, Sparse retrieval (BM25), Dense embeddings, Reciprocal Rank Fusion (RRF), Reranking |

---

## Module Breakdown

### 1. `01-numpy-nn-from-scratch`
A modular neural network framework engineered purely with NumPy and matrix calculus:
* **Layers & Activations:** Custom `Linear` (Z = XW + b, analytical gradients dW and dX), `ReLU` activation, and a `Sequential` execution container.
* **Loss & Optimization:** Mean Squared Error (MSE) loss function alongside `SGD` and `Adam` (first/second moment estimation with bias correction) optimizers.

### 2. `02-pytorch-mini-gpt`
An autoregressive Transformer Decoder (GPT) trained from scratch on character-level text (`TinyShakespeare`):
* **Attention Mechanism:** Custom implementation of Query, Key, Value projections, Scaled Dot-Product Attention, causal lower-triangular masking, and Multi-Head Attention blocks.
* **Architecture & Inference:** Token and positional embeddings, LayerNorm, residual connections, feed-forward networks, and probabilistic text generation (`generate.py`).

### 3. `03-llm-finetuning-alignment`
Low-level implementations of modern LLM adaptation, memory optimization, and preference alignment techniques:
* **Parameter-Efficient Fine-Tuning:** Rank-decomposed low-rank adaptation (`lora_from_scratch.py`) and dynamic linear layer injection (`lora_model_injection.py`).
* **Quantization & SFT:** 4-bit NormalFloat (NF4) block-wise quantization (`quantization_qlora_from_scratch.py`) and instruction-tuning with loss masking (`test_sft_masking.py`, `train_qlora_sft.py`).
* **Alignment:** Preference optimization directly via policy log-probabilities without an explicit reward model (`dpo_alignment_from_scratch.py`).

### 4. `04-rag-retrieval-lab`
Core information retrieval components designed for production-grade RAG pipelines:
* **Document Processing:** Structure-preserving Markdown chunker (`markdown_chunker.py`).
* **Hybrid Search:** Lexical matching via BM25 (`bm25_sparse.py`) combined with semantic dense retrieval and Reciprocal Rank Fusion (`dense_ve_rrf.py`).
* **Evaluation:** Cross-encoder style reranking and retrieval evaluation metrics (`reranker_ve_metrik.py`).

---

## Usage

Each module is self-contained with its own scripts, tests, and documentation. Navigate to the respective directory to inspect the implementation details or run standalone experiments:

```bash
git clone [https://github.com/ferenyilmaz13/deep-learning-lab.git](https://github.com/ferenyilmaz13/deep-learning-lab.git)
cd deep-learning-lab/02-pytorch-mini-gpt
python train.py
