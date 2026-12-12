""" Burada ağırlık ve model indirme beklemesi yaşamadan matematiği net görmek için 4 boyutlu kavram vektörleri kullanıyoruz."""

import numpy as np  # Vektör ve matris tabanlı anlamsal benzerlik (Dense Search) hesaplamaları için
from bm25_sparse import BasitBM25  # Önceki adımda yazılan seyrek arama sınıfını tekrar yazmamak için modül olarak içeri aktarır


def kosinus_benzerligi(sorgu_vektoru: np.ndarray, belge_matrisi: np.ndarray) -> list[tuple[int, float]]:
    """Sorgu vektörü ile tüm belge vektörleri arasındaki açısal (anlamsal) benzerliği hesaplar."""
    # Sorgu vektörünü tüm belge vektörleriyle aynı anda çarpar (matris-vektör çarpımı)
    nokta_carpim = np.dot(belge_matrisi, sorgu_vektoru)

    # Vektörlerin uzunluklarını (norm) hesaplar; böylece büyüklük farkı değil sadece yön (açı) benzerliği ölçülür
    belge_normlari = np.linalg.norm(belge_matrisi, axis=1)
    sorgu_normu = np.linalg.norm(sorgu_vektoru)

    # Kosinüs benzerliği formülü; "+ 1e-10" sıfır vektör gelmesi durumunda sıfıra bölme hatasını önler
    benzerlikler = nokta_carpim / (belge_normlari * sorgu_normu + 1e-10)

    # (belge_indeksi, benzerlik_skoru) ikililerini oluşturup en yüksek skordan en düşüğe sıralar
    skorlar = [(idx, float(skor)) for idx, skor in enumerate(benzerlikler)]
    return sorted(skorlar, key=lambda x: x[1], reverse=True)


def rrf_birlestir(
    bm25_sonuclari: list[tuple[int, float]],
    dense_sonuclari: list[tuple[int, float]],
    k: int = 60
) -> list[tuple[int, float]]:
    """BM25 ve Dense arama sonuçlarını ham skorlara değil, sıralama pozisyonlarına göre birleştirir."""
    rrf_skorlari = {}

    # enumerate(..., start=1): Skorun büyüklüğüne değil, kaçıncı sırada geldiğine (1, 2, 3...) bakar
    for sira, (idx, _) in enumerate(bm25_sonuclari, start=1):
        rrf_skorlari[idx] = rrf_skorlari.get(idx, 0.0) + (1.0 / (k + sira))

    # İkinci listeden (Dense) gelen sıra puanlarını da mevcut RRF skorunun üzerine ekler;
    # her iki listede üst sıralarda yer alan belge toplamda en yüksek puanı alır
    for sira, (idx, _) in enumerate(dense_sonuclari, start=1):
        rrf_skorlari[idx] = rrf_skorlari.get(idx, 0.0) + (1.0 / (k + sira))

    # Birleştirilmiş nihai RRF skorlarına göre büyükten küçüğe sıralar
    return sorted(rrf_skorlari.items(), key=lambda x: x[1], reverse=True)


if __name__ == "__main__":
    # Örnek doküman parçaları
    parcalar = [
        "RAG mimarisi dis kaynaklardan bilgi cekerek halusinasyonu azaltir.",
        "BM25 algoritmasi kelime ortusmesine dayali seyrek arama yapar.",
        "def rrf_hesapla(sira_bm25, sira_dense): hibrit skor dondurur.",
        "vLLM ve PagedAttention GPU belleginde KV cache parcalanmasini onler."
    ]

    # Kavram boyutları: [RAG/Halusinasyon, Arama/BM25, Kod/Fonksiyon, GPU/Bellek]
    belge_vektorleri = np.array([
        [0.95, 0.20, 0.00, 0.10],  # Belge 0
        [0.30, 0.95, 0.00, 0.00],  # Belge 1
        [0.10, 0.50, 0.95, 0.00],  # Belge 2
        [0.10, 0.00, 0.10, 0.98],  # Belge 3
    ])

    # Test Senaryosu: Metinde "uydurma" kelimesi geçmediği için BM25 Belge 0'ı göremez (0.0000 verir),
    # yalnızca "arama" ve "algoritmasi" kelimelerinden Belge 1'i yakalar.
    # Dense Search ise "uydurma" ile "halusinasyon" yakınlığını vektör üzerinden yakalayarak Belge 0'ı öne çıkarır.
    sorgu = "uydurma sorunu ve arama algoritmasi"
    sorgu_vektoru = np.array([0.85, 0.70, 0.00, 0.00])

    # Hem kelime tabanlı (BM25) hem anlamsal (Dense) aramayı çalıştırıp RRF ile en dengeli sıralamayı üretir
    bm25_motoru = BasitBM25(parcalar)
    bm25_sira = bm25_motoru.skorla(sorgu)
    dense_sira = kosinus_benzerligi(sorgu_vektoru, belge_vektorleri)
    hibrit_sira = rrf_birlestir(bm25_sira, dense_sira)

    print("--- BM25 Sıralaması ---")
    for idx, skor in bm25_sira:
        print(f"Belge {idx} | Skor: {skor:.4f}")

    print("\n--- Dense (Kosinüs) Sıralaması ---")
    for idx, skor in dense_sira:
        print(f"Belge {idx} | Skor: {skor:.4f}")

    print("\n--- Hibrit RRF Sıralaması ---")
    for idx, skor in hibrit_sira:
        print(f"Belge {idx} | RRF: {skor:.4f} -> {parcalar[idx]}")