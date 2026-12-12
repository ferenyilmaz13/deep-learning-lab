# Deep Learning & LLM Lab

*[Click here for English Documentation (README.md)](./README.md)*

Üst düzey hazır kütüphane soyutlamalarına bağımlı kalmadan, sıfırdan Derin Öğrenme ve Büyük Dil Modeli (LLM) temellerini ele alan uygulamalı mühendislik ve laboratuvar arşivi. Bu depo; ham matris türevlerinden başlayarak Transformer mimarilerine, parametre verimli ince ayar (Fine-Tuning) yöntemlerine, model hizalamaya (Alignment) ve hibrit RAG sistemlerine uzanan dört temel aşamayı tek çatı altında toplar.

---

## Depo Mimarisi

| Modül | Ana Odak | Araçlar | Temel Uygulamalar |
| :--- | :--- | :--- | :--- |
| **[`01-numpy-nn-from-scratch`](./01-numpy-nn-from-scratch)** | Matematiksel Temeller & Geri Yayılım | Python, NumPy | Elle ileri/geri yayılım (Backpropagation), Linear & ReLU katmanları, MSE kaybı, SGD & Adam optimizasyonu |
| **[`02-pytorch-mini-gpt`](./02-pytorch-mini-gpt)** | Transformer Decoder Mimarisi | PyTorch | Karakter tabanlı otoregresif dil modeli, Self-Attention, Causal Masking, Multi-Head Attention |
| **[`03-llm-finetuning-alignment`](./03-llm-finetuning-alignment)** | PEFT, Niceleme & Hizalama | PyTorch | Sıfırdan LoRA, 4-bit NF4 Double Quantization (QLoRA), Supervised Fine-Tuning (SFT), Direct Preference Optimization (DPO) |
| **[`04-rag-retrieval-lab`](./04-rag-retrieval-lab)** | Bilgi Geri Çağırımlı Üretim (RAG) | Python, IR Metrikleri | Markdown tabanlı parçalama (chunking), BM25 seyrek arama, Dense vektörler, RRF füzyonu ve Reranker |

---

## Modül Detayları

### 1. `01-numpy-nn-from-scratch`
Yalnızca NumPy ve matris kalkülüsü kullanılarak sıfırdan kodlanmış modüler yapay sinir ağı kütüphanesi:
* **Katmanlar ve Aktivasyonlar:** Analitik türev hesaplamalı (`dW`, `dX`) özel `Linear` katmanı, `ReLU` aktivasyonu ve modüler `Sequential` akış yapısı.
* **Kayıp ve Optimizasyon:** Ortalama Kare Hata (`MSE`) kayıp fonksiyonu ile `SGD` ve bias düzeltmeli `Adam` optimizasyon algoritmaları.

### 2. `02-pytorch-mini-gpt`
Karakter tabanlı veri seti (`TinyShakespeare`) üzerinde sıfırdan eğitilen otoregresif Transformer Decoder (GPT) mimarisi:
* **Dikkat (Attention) Mekanizması:** Query, Key, Value projeksiyonları, ölçeklenmiş iç çarpım dikkati, gelecek token'ları gizleyen alt üçgen maskeleme (`Causal Masking`) ve çok başlı dikkat (`Multi-Head Attention`) blokları.
* **Mimari ve Çıkarım:** Token ve konumsal gömmeler (`Embeddings`), LayerNorm, kestirme bağlantılar (`Residual Connections`) ve olasılıksal metin üretimi (`generate.py`).

### 3. `03-llm-finetuning-alignment`
Modern LLM adaptasyonu, bellek optimizasyonu ve insan tercihlerine hizalama tekniklerinin düşük seviyeli uygulamaları:
* **Parametre Verimli İnce Ayar:** Düşük dereceli matris ayrıştırması (`lora_from_scratch.py`) ve mevcut modellere dinamik katman enjeksiyonu (`lora_model_injection.py`).
* **Niceleme (Quantization) ve SFT:** 4-bit NormalFloat (NF4) blok tabanlı niceleme (`quantization_qlora_from_scratch.py`) ve talimat ince ayarı için kayıp maskeleme (`test_sft_masking.py`, `train_qlora_sft.py`).
* **Model Hizalama:** Ayrı bir ödül modeline ihtiyaç duymadan doğrudan politika olasılıkları üzerinden tercih optimizasyonu (`dpo_alignment_from_scratch.py`).

### 4. `04-rag-retrieval-lab`
Üretim seviyesindeki RAG sistemleri için temel bilgi erişim ve sıralama bileşenleri:
* **Belge Parçalama:** Başlık ve yapı bütünlüğünü koruyan Markdown chunker (`markdown_chunker.py`).
* **Hibrit Arama:** Kelime tabanlı BM25 (`bm25_sparse.py`) ile anlamsal vektör aramasını Reciprocal Rank Fusion (`dense_ve_rrf.py`) ile birleştiren arama motoru.
* **Değerlendirme:** Yeniden sıralama (Reranking) ve bilgi erişim başarı metrikleri (`reranker_ve_metrik.py`).

---

## Kullanım

Her modül kendi bağımsız betiklerini, testlerini ve dokümantasyonunu içerir. İlgili klasöre geçerek kodları inceleyebilir ve çalıştırabilirsiniz:

```bash
git clone [https://github.com/ferenyilmaz13/deep-learning-lab.git](https://github.com/ferenyilmaz13/deep-learning-lab.git)
cd deep-learning-lab/02-pytorch-mini-gpt
python train.py
```
---

### Tek Komutla Yükleme

Terminalde `deep-learning-lab` klasörünün içindeyken dosyaları oluşturup kaydettikten sonra şu komutlarla GitHub'a gönderebilirsin:

```bash
git add README.md README_TR.md
git commit -m "docs: add detailed bilingual README documentation"
git push
```
