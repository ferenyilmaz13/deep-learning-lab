# Sıfırdan RAG Laboratuvarı (`04-rag-retrieval-lab`)

*[Click here for English Documentation (README.md)](./README.md)*

LangChain veya ChromaDB gibi üst düzey hazır çerçevelere (framework) bağımlı kalmadan, bir **Retrieval-Augmented Generation (RAG)** hattının temel bileşenlerini izole modüller üzerinden sıfırdan öğrenmek ve test etmek amacıyla oluşturulmuş deneysel laboratuvar.

---

## Proje Yapısı

```text
04-rag-retrieval-lab/
├── markdown_chunker.py     # SHA-256 hash doğrulaması + yapı duyarlı Markdown parçalayıcı
├── bm25_sparse.py          # Sıfırdan kodlanmış BM25 seyrek arama (sparse retrieval) motoru
├── dense_ve_rrf.py         # NumPy kosinüs benzerliği + Reciprocal Rank Fusion (RRF) birleştirici
├── reranker_ve_metrik.py   # Yeniden sıralama (reranking) mantığı + Recall@K ve MRR değerlendirme metrikleri
├── test_not.md             # Parçalama (chunking) testleri için örnek Markdown dosyası
├── notes.md                # Öğrenilen tüm RAG kavramlarını özetleyen çalışma notları
├── README.md               # İngilizce proje dokümantasyonu
└── README_TR.md            # Türkçe proje dokümantasyonu
```

## Modül Özeti

1. **`markdown_chunker.py`**: `.md` dosyalarının SHA-256 parmak izini hesaplar; `#`, `##` başlık hiyerarşisini koruyarak ve kod bloklarının (` ``` `) ortadan bölünmesini engelleyerek belgeleri parçalara (chunk) ayırır.
2. **`bm25_sparse.py`**: Harici arama kütüphaneleri kullanmadan sıfırdan TF-IDF tabanlı BM25 skorlamasını uygular; fonksiyon isimleri ve teknik terimler için birebir anahtar kelime eşleşmelerini yakalar.
3. **`dense_ve_rrf.py`**: NumPy kosinüs benzerliği üzerinden yoğun (dense) vektör benzerliğini hesaplar ve hibrit arama (hybrid retrieval) için yoğun arama sonuçlarını Reciprocal Rank Fusion (RRF) formülüyle BM25 sıralamalarıyla birleştirir.
4. **`reranker_ve_metrik.py`**: RRF tarafından döndürülen aday parçaları yeniden puanlar (reranking) ve test sorguları üzerindeki geri getirme kalitesini Recall@K ve MRR (Mean Reciprocal Rank) metrikleriyle ölçer.

## Kurulum ve Çalıştırma

### 1. Sanal Ortam ve Bağımlılıklar

```bash
# Sanal ortam oluşturma ve aktifleştirme (Linux/macOS)
python3 -m venv .venv-rag
source .venv-rag/bin/activate  # Windows için: .venv-rag\Scripts\activate

# Tek harici bağımlılığı yükleme (dense_ve_rrf.py için gereklidir)
pip install numpy
```

### 2. Modülleri Çalıştırma

Hattın her bir aşamasındaki çıktıları gözlemlemek için modülleri sırayla çalıştırın:

```bash
python markdown_chunker.py
python bm25_sparse.py
python dense_ve_rrf.py
python reranker_ve_metrik.py
```

## Depo ve Lisans Bilgisi

- **Ana Depo:** `ferenyilmaz13/deep-learning-lab`
- **Lisans:** MIT Lisansı
