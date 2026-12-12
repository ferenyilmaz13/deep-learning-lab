# LLM Fine-Tuning, Quantization & Alignment from Scratch

*[Türkçe Dokümantasyon için tıklayın (README_TR.md)](./README_TR.md)*

This module covers Stage 3 of the Deep Learning & LLM Engineering Lab: adapting pre-trained Large Language Models to specific instructions, optimizing memory footprints via quantization, and aligning outputs with human preferences. It includes both low-level PyTorch implementations coded from scratch and practical end-to-end pipelines built with Hugging Face and BitsAndBytes.

---

## Core Concepts & Implementations

* **Supervised Fine-Tuning (SFT):** Instruction-tuning data formatting and loss masking (`-100` label masking) to compute gradients exclusively on assistant responses rather than user prompts.
* **LoRA (Low-Rank Adaptation):** Freezing base model weights ($W_0$), decomposing weight updates into low-rank trainable matrices ($B \cdot A$), dynamically injecting adapters into linear layers, and merging weights ($W = W_0 + BA \cdot \frac{\alpha}{r}$) for zero-latency inference.
* **QLoRA (Quantized LoRA):** 4-bit NormalFloat (`NF4`) block-wise quantization, Double Quantization (quantizing the quantization constants), `BFloat16` compute precision, and multi-layer linear adapter injection.
* **DPO (Direct Preference Optimization):** Aligning language models directly with human preference pairs (chosen vs. rejected) using a binary cross-entropy objective over policy and reference log-probabilities—eliminating the need for a separate reward model or RLHF loop.
* **Practical Ecosystem Integration:** End-to-end instruction fine-tuning and interactive inference using Hugging Face (`transformers`, `peft`, `trl`) and `bitsandbytes`.

---

## Project Structure

```text
03-llm-finetuning-alignment/
├── test_sft_masking.py                 # SFT prompt masking & cross-entropy loss verification
├── lora_from_scratch.py                # LoRA layer math, weight freezing, and zero-latency merging
├── lora_model_injection.py             # Dynamic LoRA injection into pre-existing neural network modules
├── quantization_qlora_from_scratch.py  # 4-bit NF4 quantization, Double Quantization & BFloat16 compute
├── dpo_alignment_from_scratch.py       # Reward-model-free DPO loss & implicit reward margin calculation
├── sft_data.jsonl                      # Sample instruction-following dataset in JSONL format
├── train_qlora_sft.py                  # Practical QLoRA SFT training pipeline via Hugging Face & BitsAndBytes
├── chat_with_model.py                  # Interactive CLI chat script for the fine-tuned adapter model
├── README.md                           # English documentation
└── README_TR.md                        # Turkish documentation
```
