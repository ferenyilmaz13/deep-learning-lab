# Mini-GPT: Transformer / GPT Architecture from Scratch with PyTorch

*[Türkçe Dokümantasyon için tıklayın (README_TR.md)](./README_TR.md)*

This project is a lightweight, trainable implementation of the Transformer Decoder (GPT) architecture coded step-by-step from scratch using PyTorch, without relying on any high-level model libraries (such as Hugging Face).

Operating as a character-level autoregressive language model, it performs probabilistic text generation based on a given input prompt.

## Architectural & Technical Features

* **Causal Self-Attention:** Lower-triangular masking mechanism (`causal mask`) that prevents tokens from attending to future characters during training.
* **Multi-Head Attention:** Multi-headed attention structure capable of learning diverse contextual relationships in text simultaneously.
* **Positional & Token Embeddings:** Projects both semantic identity and positional sequence information of characters into a dense vector space.
* **Transformer Block:** Modular decoder block reinforced with Residual Connections, Layer Normalization, and Feed-Forward Neural Networks (FFN).
* **Dynamic Configuration Management:** Automatic synchronization of model hyperparameters (`n_embd`, `n_head`, `n_layer`, `block_size`) with the vocabulary dictionary (`vocab.pkl`) during training.
* **Temperature Scaling Inference:** Autoregressive text generation (`generate.py`) utilizing a temperature parameter to control output diversity and determinism.

## Project Structure

```text
02-pytorch-mini-gpt/
├── model.py      # Self-Attention, Multi-Head Attention, Block, and MiniGPT classes
├── train.py      # Data preprocessing, training loop, and checkpoint saving
├── generate.py   # Inference script to load the trained model and generate text
├── input.txt     # Training text corpus (e.g., TinyShakespeare)
├── test_files/   # Unit tests and verification scripts
├── README.md     # English project documentation
└── README_TR.md  # Turkish project documentation
```
