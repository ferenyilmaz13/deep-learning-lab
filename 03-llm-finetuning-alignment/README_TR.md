# Sıfırdan LLM İnce Ayar (Fine-Tuning), Niceleme (Quantization) ve Hizalama (Alignment)

*[Click here for English Documentation (README.md)](./README.md)*

Bu modül, Deep Learning & LLM Lab yol haritasının 3. aşamasını kapsamaktadır: önceden eğitilmiş Büyük Dil Modellerini (LLM) talimatlara uyarlama, niceleme (quantization) teknikleriyle bellek tüketimini optimize etme ve model çıktılarını insan tercihlerine göre hizalama. Çalışma; saf PyTorch ile sıfırdan kodlanmış düşük seviyeli mimari uygulamaları ile Hugging Face ve BitsAndBytes ekosistemleri üzerinden kurulan uçtan uca pratik eğitim hattını bir araya getirir.

---

## Kapsam ve Kazanımlar

- **Supervised Fine-Tuning (SFT - Talimat İnce Ayarı):** Talimat veri seti formatlama ve gradyanların kullanıcı istemleri yerine yalnızca model yanıtları üzerinden hesaplanmasını sağlayan kayıp maskeleme (`-100` target masking) mekanizması.
- **LoRA (Low-Rank Adaptation):** Ana model ağırlıklarını (`W0`) dondurma, ağırlık güncellemelerini düşük rütbeli eğitilebilir matrislere (`B * A`) ayrıştırma, lineer katmanlara dinamik adaptör enjekte etme ve çıkarım (inference) aşamasında gecikmesiz birleştirme (`W = W0 + (B * A) * (alpha / r)`).
- **QLoRA (Quantized LoRA):** 4-bit NormalFloat (`NF4`) blok tabanlı niceleme, Double Quantization (niceleme sabitlerinin tekrar nicelenmesi), `BFloat16` hesaplama hassasiyeti ve tüm lineer katmanlara adaptör ekleme.
- **DPO (Direct Preference Optimization):** Ayrı bir ödül modeli (Reward Model) veya RLHF döngüsüne ihtiyaç duymadan, politika ve referans model log-olasılıkları üzerinden ikili çapraz entropi (binary cross-entropy) kaybıyla doğrudan tercih hizalaması.
- **Hugging Face + BitsAndBytes Pratik Kurulumu:** `transformers`, `peft`, `trl` ve `bitsandbytes` kütüphaneleriyle gerçek model üzerinde QLoRA SFT eğitimi ve etkileşimli sohbet çıkarımı.

---

## Proje Yapısı

```text
03-llm-finetuning-alignment/
├── test_sft_masking.py                 # SFT prompt maskeleme ve çapraz entropi kayıp doğrulaması
├── lora_from_scratch.py                # Sıfırdan LoRA matematiği, ağırlık dondurma ve gecikmesiz birleştirme
├── lora_model_injection.py             # Mevcut sinir ağı katmanlarına dinamik LoRA adaptör enjeksiyonu
├── quantization_qlora_from_scratch.py  # 4-bit NF4 niceleme, Double Quantization ve BFloat16 hesaplama
├── dpo_alignment_from_scratch.py       # Ödül modelsiz DPO kaybı ve örtük ödül marjı (reward margin) hesabı
├── sft_data.jsonl                      # JSONL formatında örnek talimat-yanıt (instruction) veri seti
├── train_qlora_sft.py                  # Hugging Face & BitsAndBytes ile pratik QLoRA SFT eğitim betiği
├── chat_with_model.py                  # Eğitilen adaptör modeliyle terminal üzerinden etkileşimli sohbet
├── README.md                           # İngilizce proje dokümantasyonu
└── README_TR.md                        # Türkçe proje dokümantasyonu
```

---

## Kurulum ve Çalıştırma Adımları

### 1. Sanal Ortam ve Paket Bağımlılıkları

```bash
python -m venv venv
source venv/bin/activate  # Windows için: venv\Scripts\activate
pip install torch transformers peft trl bitsandbytes datasets accelerate
```

### 2. Sıfırdan Yazılan Betiklerin Çalıştırılması

```bash
python test_sft_masking.py
python lora_from_scratch.py
python lora_model_injection.py
python quantization_qlora_from_scratch.py
python dpo_alignment_from_scratch.py
```

### 3. Pratik QLoRA Eğitimi ve Model Çıkarımı

```bash
python train_qlora_sft.py
python chat_with_model.py
```

---

## Doğrulanmış Deneysel Sonuçlar

Sıfırdan yazılan modüllerin yerel ortamda çalıştırılmasıyla elde edilen doğrulanmış metrikler:

| Deney / Modül | Ölçülen Metrik | Doğrulanmış Sonuç |
| :--- | :--- | :--- |
| **QLoRA** (`quantization_qlora_from_scratch.py`) | Bellek Tasarrufu (FP32'den 4-bit NF4 + Double Quant'a) | `%74.21` bellek tasarrufu |
| **DPO** (`dpo_alignment_from_scratch.py`) | Örtük Ödül Marjı (Implicit Reward Margin) | `+1.7609` |

---

## Referans Makaleler

- **LoRA:** Hu et al. (2021) — *LoRA: Low-Rank Adaptation of Large Language Models* ([arXiv:2106.09685](https://arxiv.org/abs/2106.09685))
- **InstructGPT (SFT & RLHF):** Ouyang et al. (2022) — *Training language models to follow instructions with human feedback* ([arXiv:2203.02155](https://arxiv.org/abs/2203.02155))
- **QLoRA:** Dettmers et al. (2023) — *QLoRA: Efficient Finetuning of Quantized LLMs* ([arXiv:2305.14314](https://arxiv.org/abs/2305.14314))
- **DPO:** Rafailov et al. (2023) — *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290))

---

## Depo ve Lisans Bilgisi

- **Ana Depo:** [ferenyilmaz13/deep-learning-lab](https://github.com/ferenyilmaz13/deep-learning-lab)
- **Lisans:** MIT Lisansı
