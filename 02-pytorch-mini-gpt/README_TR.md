# Mini-GPT: PyTorch ile Sıfırdan Transformer / GPT Mimarisi

*[Click here for English Documentation (README.md)](./README.md)*

Bu proje, Transformer Decoder (GPT) mimarisinin PyTorch kullanılarak herhangi bir hazır yüksek seviyeli model kütüphanesi (Hugging Face vb.) olmadan, sıfırdan adım adım kodlanmış hafif ve eğitilebilir bir uygulamasıdır.

Proje, karakter tabanlı (character-level) bir otoregresif dil modeli olarak çalışmakta; verilen girdi metinleri (prompt) üzerinden olasılıksal metin üretimi gerçekleştirmektedir.

## Mimari ve Teknik Özellikler

* **Causal Self-Attention:** Gelecekteki karakterlerin görülmesini engelleyen alt üçgen maskeleme (causal mask) mekanizması.
* **Multi-Head Attention:** Metindeki farklı bağlamsal ilişkileri eşzamanlı öğrenebilen çok başlıklı dikkat yapısı.
* **Positional & Token Embeddings:** Karakter dizilimindeki hem anlamsal hem de konumsal bilgiyi vektör uzayına aktarma.
* **Transformer Block:** Artık bağlantılar (Residual Connections), Layer Normalization ve Feed-Forward Neural Networks (FFN) ile desteklenmiş blok yapısı.
* **Dinamik Konfigürasyon Yönetimi:** Model eğitimi sırasında kullanılan hiperparametrelerin (`n_embd`, `n_head`, `n_layer`, `block_size`) sözlük (`vocab.pkl`) dosyasıyla otomatik senkronizasyonu.
* **Temperature Scaling Inference:** Üretim sırasında metin çeşitliliğini/kararlılığını kontrol eden sıcaklık parametreli otoregresif çıkarım (`generate.py`).

## Proje Yapısı

```text
02-pytorch-mini-gpt/
├── model.py      # Self-Attention, Multi-Head Attention, Block ve MiniGPT sınıfları
├── train.py      # Veri işleme, model eğitimi ve ağırlık kaydetme döngüsü
├── generate.py   # Eğitilmiş modeli yükleyip anında metin üreten çıkarım kodu
├── input.txt     # Eğitimde kullanılan metin veri seti (örn: TinyShakespeare)
├── test_files/   # Test ve doğrulama betikleri
├── README.md     # İngilizce proje dokümantasyonu
└── README_TR.md  # Türkçe proje dokümantasyonu
```

---

### Terminalden Güncelleme Komutu

`02-pytorch-mini-gpt` klasörü içine bu iki dosyayı kaydettikten sonra ana dizinden (`deep-learning-lab`) şu komutlarla yükleyebilirsin:

```bash
git add 02-pytorch-mini-gpt/README.md 02-pytorch-mini-gpt/README_TR.md
git commit -m "docs(mini-gpt): add bilingual English and Turkish READMEs"
git push
```
