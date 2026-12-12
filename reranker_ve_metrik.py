import re  # Metinleri kelimelere ayırmak (regex) için


def kelime_seti(metin: str) -> set[str]:
    """Metindeki bilgi taşımayan durak kelimeleri (stopwords) temizleyip benzersiz kelime kümesi döndürür."""
    # "ve", "ile" gibi gürültü kelimelerinin (ör. Belge 3'ün sırf 've' yüzünden puan alması gibi) skoru bozmasını engeller
    durak_kelimeler = {"ve", "ile", "ne", "nedir", "bu", "bir", "icin"}
    kelimeler = set(re.findall(r"\w+", metin.lower()))
    return kelimeler - durak_kelimeler


def rerank_yap(
    sorgu: str,
    aday_indeksler: list[int],
    belgeler: list[str]
) -> list[tuple[int, float]]:
    """
    Cross-Encoder mantığı: Sorgu ve adayı birlikte inceleyip
    anlam/kavram eşleşmesine göre yeniden puanlar.
    (Büyük model indirmeden mantığı anında test etmek için simüle edilmiştir)
    """
    # Anlamsal yakınlıkları simüle etmek için kullanılan eş anlamlı / kavram sözlüğü
    kavram_sozlugu = {
        "uydurma": "halusinasyon",
        "bellek": "gpu",
        "fonksiyon": "def",
    }

    # Sorgudaki anlamlı kelimeleri çıkarır ve varsa kavram sözlüğündeki karşılıklarıyla genişletir
    sorgu_kelimeleri = kelime_seti(sorgu)
    genisletilmis_sorgu = set(sorgu_kelimeleri)
    for k in sorgu_kelimeleri:
        if k in kavram_sozlugu:
            genisletilmis_sorgu.add(kavram_sozlugu[k])

    yeni_skorlar = []
    # RRF'ten gelen aday listesini (aday_indeksler) tek tek değerlendirip 0.0 - 1.0 arası yeni alaka puanı üretir
    for idx in aday_indeksler:
        belge_kelimeleri = kelime_seti(belgeler[idx])
        ortak = genisletilmis_sorgu & belge_kelimeleri
        # "+ 1e-10" sorgu tamamen durak kelimelerden oluşursa oluşabilecek sıfıra bölme hatasını önler
        skor = len(ortak) / (len(genisletilmis_sorgu) + 1e-10)
        yeni_skorlar.append((idx, skor))

    # Yeni hesaplanan alaka skoruna (x[1]) göre büyükten küçüğe yeniden sıralar
    return sorted(yeni_skorlar, key=lambda x: x[1], reverse=True)


def recall_at_k(tahmin_sirasi: list[int], dogru_id: int, k: int) -> float:
    """İlk k sonuç diliminde (tahmin_sirasi[:k]) doğru belgenin bulunup bulunmadığını ölçer (1.0 veya 0.0)."""
    # Bu metrik kapsamlı projelerde Recall@3 olarak kullanılacaktır
    return 1.0 if dogru_id in tahmin_sirasi[:k] else 0.0


def reciprocal_rank(tahmin_sirasi: list[int], dogru_id: int) -> float:
    """Doğru belgenin kaçıncı sırada (1., 2., ...) bulunduğunu tespit edip 1 / sıra değerini döndürür."""
    if dogru_id in tahmin_sirasi:
        sira = tahmin_sirasi.index(dogru_id) + 1
        return 1.0 / sira
    return 0.0


if __name__ == "__main__":
    belgeler = [
        "RAG mimarisi dis kaynaklardan bilgi cekerek halusinasyonu azaltir.",
        "BM25 algoritmasi kelime ortusmesine dayali seyrek arama yapar.",
        "def rrf_hesapla(sira_bm25, sira_dense): hibrit skor dondurur.",
        "vLLM ve PagedAttention GPU belleginde KV cache parcalanmasini onler."
    ]

    # Mini test seti: (sorgu, RRF'ten gelen aday sırası, gerçek doğru belge ID'si)
    test_sorulari = [
        ("uydurma sorunu nasil azalir", [1, 0, 3, 2], 0),
        ("rrf_hesapla fonksiyonu", [2, 1, 0, 3], 2),
        ("GPU bellek parcalanmasi", [3, 0, 1, 2], 3),
    ]

    toplam_recall_2 = 0.0
    toplam_rr = 0.0

    for sorgu, rrf_adaylari, dogru_id in test_sorulari:
        # RRF adaylarını Cross-Encoder mantığıyla yeniden sırala
        reranked = rerank_yap(sorgu, rrf_adaylari, belgeler)
        yeni_sira = [idx for idx, _ in reranked]

        # Değerlendirme metriklerini hesapla
        r2 = recall_at_k(yeni_sira, dogru_id, k=2)
        rr = reciprocal_rank(yeni_sira, dogru_id)
        toplam_recall_2 += r2
        toplam_rr += rr

        print(f"Sorgu: '{sorgu}'")
        print(f"  RRF Sırası: {rrf_adaylari} -> Rerank Sonrası: {yeni_sira}")
        print(f"  Doğru ID: {dogru_id} | Recall@2: {r2} | RR: {rr:.2f}\n")

    # Tüm test sorularından gelen RR değerlerinin ortalaması MRR (Mean Reciprocal Rank) skorunu verir.
    # MRR = 1.00 çıkması, her soruda doğru belgenin 1. sıraya yerleştiğini gösterir.
    n = len(test_sorulari)
    print(f"=== GENEL SONUÇLAR ===")
    print(f"Recall@2: {toplam_recall_2 / n:.2f}")
    print(f"MRR     : {toplam_rr / n:.2f}")