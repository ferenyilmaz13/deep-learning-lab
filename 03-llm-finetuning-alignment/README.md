# LLM Fine-Tuning, Quantization & Alignment from Scratch

*[Türkçe Dokümantasyon için tıklayın (README_TR.md)](./README_TR.md)*

This module covers Stage 3 of the Deep Learning & LLM Lab: adapting pre-trained Large Language Models (LLMs) to follow instructions, reducing memory consumption through quantization, and aligning model outputs with human preferences. It combines low-level PyTorch implementations written from scratch with a practical end-to-end training pipeline built using Hugging Face and BitsAndBytes.

---

## Core Concepts & Implementations

- **Supervised Fine-Tuning (SFT):** Instruction-tuning dataset formatting and loss masking (`-100` target masking) so that gradients are computed exclusively on assistant responses rather than user prompts.
- **LoRA (Low-Rank Adaptation):** Freezing base model weights (`W0`), decomposing weight updates into trainable low-rank matrices (`B * A`), dynamically injecting adapters into linear layers, and merging weights (`W = W0 + (B * A) * (alpha / r)`) for zero-latency inference.
- **QLoRA (Quantized LoRA):** 4-bit NormalFloat (`NF4`) block-wise quantization, Double Quantization (quantizing the quantization constants themselves), `BFloat16` compute precision, and injecting adapters across all linear layers.
- **DPO (Direct Preference Optimization):** Aligning language models directly with human preference pairs (chosen vs. rejected) using a binary cross-entropy loss over policy and reference log-probabilities—eliminating the need for a separate reward model or RLHF loop.
- **Practical Ecosystem Integration:** End-to-end instruction fine-tuning and interactive CLI inference using Hugging Face (`transformers`, `peft`, `trl`) and `bitsandbytes`.

---

## Project Structure

```text
03-llm-finetuning-alignment/
├── test_sft_masking.py                 # SFT prompt masking & cross-entropy loss verification
├── lora_from_scratch.py                # LoRA layer math, weight freezing & zero-latency merging
├── lora_model_injection.py             # Dynamic LoRA adapter injection into neural network layers
├── quantization_qlora_from_scratch.py  # 4-bit NF4 quantization, Double Quantization & BFloat16 compute
├── dpo_alignment_from_scratch.py       # Reward-model-free DPO loss & implicit reward margin calculation
├── sft_data.jsonl                      # Sample instruction-response dataset in JSONL format
├── train_qlora_sft.py                  # Practical QLoRA SFT pipeline via Hugging Face & BitsAndBytes
├── chat_with_model.py                  # Interactive CLI chat script for the fine-tuned adapter model
├── README.md                           # English project documentation
└── README_TR.md                        # Turkish project documentation
```

---

## Setup & Execution

### 1. Environment & Dependencies

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install torch transformers peft trl bitsandbytes datasets accelerate
```

### 2. Running From-Scratch Scripts

```bash
python test_sft_masking.py
python lora_from_scratch.py
python lora_model_injection.py
python quantization_qlora_from_scratch.py
python dpo_alignment_from_scratch.py
```

### 3. Running Practical Fine-Tuning & Inference

```bash
python train_qlora_sft.py
python chat_with_model.py
```

---

## Verified Experimental Results

The from-scratch implementations were benchmarked locally and verified with the following results:

| Experiment | Metric | Verified Result |
| :--- | :--- | :--- |
| **QLoRA** (`quantization_qlora_from_scratch.py`) | Memory Footprint Reduction (FP32 to 4-bit NF4 + Double Quant) | `74.21%` reduction |
| **DPO** (`dpo_alignment_from_scratch.py`) | Implicit Reward Margin (Chosen vs. Rejected Log-Ratio) | `+1.7609` |

---

## Reference Papers

- **LoRA:** Hu et al. (2021) — *LoRA: Low-Rank Adaptation of Large Language Models* ([arXiv:2106.09685](https://arxiv.org/abs/2106.09685))
- **InstructGPT (SFT & RLHF):** Ouyang et al. (2022) — *Training language models to follow instructions with human feedback* ([arXiv:2203.02155](https://arxiv.org/abs/2203.02155))
- **QLoRA:** Dettmers et al. (2023) — *QLoRA: Efficient Finetuning of Quantized LLMs* ([arXiv:2305.14314](https://arxiv.org/abs/2305.14314))
- **DPO:** Rafailov et al. (2023) — *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290))

---

## Repository & License

- **Main Repository:** [ferenyilmaz13/deep-learning-lab](https://github.com/ferenyilmaz13/deep-learning-lab)
- **License:** MIT License
