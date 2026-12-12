import math  # IDF formülündeki logaritma (math.log) hesabı için
import re  # Regex ile noktalama işaretlerini atıp kelimeleri ayıklamak için
from collections import Counter  # Kelime frekanslarını ve belge sıklıklarını hızlıca saymak için


def tokenize(metin: str) -> list[str]:
    """Metni küçük harfe çevirip noktalama işaretlerinden arındırarak kelime listesine dönüştürür."""
    # Tüm metni küçük harfe çevirerek büyük/küçük harf duyarlılığını kaldırır ("RAG" == "rag")
    # Harf, rakam ve alt çizgi (_) bloklarını yakalar; parantez, nokta vb. işaretleri eler
    return re.findall(r"\w+", metin.lower())


class BasitBM25:
    def __init__(self, belgeler: list[str], k1: float = 1.5, b: float = 0.75):
        # k1: Aynı kelimenin belgede çok tekrar etmesinin skora katkısını sınırlayan doygunluk katsayısı
        self.k1 = k1
        # b: Uzun belgelerin haksız yere yüksek puan almasını dengeleyen uzunluk cezası katsayısı (0: kapalı, 1: tam)
        self.b = b

        # İndekslenen toplam belge (chunk) sayısı
        self.belge_sayisi = len(belgeler)
        # Her belgeyi tokenize ederek kelime listelerine dönüştürür
        self.tokenize_belgeler = [tokenize(b) for b in belgeler]
        # Her belgenin toplam kelime sayısını sırayla saklar
        self.belge_uzunluklari = [len(t) for t in self.tokenize_belgeler]
        # Tüm belgelerin ortalama kelime uzunluğu (uzunluk normalizasyonu için referans değer)
        self.ortalama_uzunluk = sum(self.belge_uzunluklari) / self.belge_sayisi
        # İndeks kurulurken her kelimenin nadirlik (IDF) puanını bir kez hesaplayıp önbelleğe alır
        self.idf = self._idf_hesapla()

    def _idf_hesapla(self) -> dict[str, float]:
        """Her kelimenin tüm koleksiyondaki nadirlik (IDF) puanını hesaplar."""
        # Her kelimenin kaç farklı belgede geçtiğini (document frequency) tutacak sayaç
        belge_frekansi = Counter()

        for kelimeler in self.tokenize_belgeler:
            # set() ile aynı belgede tekrar eden kelimeler tek sayılır; çünkü IDF koleksiyon genelindeki yaygınlığı ölçer
            for kelime in set(kelimeler):
                belge_frekansi[kelime] += 1

        idf_sozlugu = {}
        for kelime, df in belge_frekansi.items():
            # Klasik BM25 IDF formülü: df küçükse (kelime nadirse) puan büyür, büyükse 0'a yaklaşır.
            # "+ 1.0" ifadesi negatif logaritma oluşmasını engeller.
            idf_sozlugu[kelime] = math.log(
                (self.belge_sayisi - df + 0.5) / (df + 0.5) + 1.0
            )
        return idf_sozlugu

    def skorla(self, sorgu: str) -> list[tuple[int, float]]:
        """Verilen sorguya göre tüm belgeleri puanlar ve en alakalıdan en az alakalıya sıralar."""
        # Sorguyu da belgelerle aynı kurallara göre kelimelere ayırır
        sorgu_kelimeleri = tokenize(sorgu)
        # (belge_indeksi, toplam_skor) ikililerini tutacak sonuç listesi
        skorlar = []

        for idx, kelimeler in enumerate(self.tokenize_belgeler):
            # Mevcut belgenin içinde hangi kelimenin kaç kez geçtiğini (tf - term frequency) sayar
            frekanslar = Counter(kelimeler)
            belge_uzunlugu = self.belge_uzunluklari[idx]
            toplam_skor = 0.0

            for kelime in sorgu_kelimeleri:
                # Kelime koleksiyondaki hiçbir belgede yoksa atla
                if kelime not in self.idf:
                    continue

                tf = frekanslar[kelime]
                # Kelime bu belgede geçmiyorsa puanı 0'dır; hem gereksiz hesabı hem sıfıra bölme riskini önler
                if tf == 0:
                    continue

                # BM25 çekirdek formülü:
                # Pay: tf arttıkça skoru artırır ancak k1 katsayısı ile doygunluğa ulaştırır
                pay = tf * (self.k1 + 1)
                # Payda: Belge ortalamadan uzunsa büyüyerek puanı törpüler, kısaysa puanı korur
                payda = tf + self.k1 * (
                    1 - self.b + self.b * (belge_uzunlugu / self.ortalama_uzunluk)
                )
                # Kelimenin nadirlik katsayısı (IDF) ile belge içi ağırlığını çarpıp toplama ekler
                toplam_skor += self.idf[kelime] * (pay / payda)

            skorlar.append((idx, toplam_skor))

        # İkililerin 2. elemanına (x[1] -> toplam_skor) göre büyükten küçüğe sıralar
        return sorted(skorlar, key=lambda x: x[1], reverse=True)


if __name__ == "__main__":
    # Örnek doküman parçaları (chunks)
    parcalar = [
        "RAG mimarisi dis kaynaklardan bilgi cekerek halusinasyonu azaltir.",
        "BM25 algoritmasi kelime ortusmesine dayali seyrek arama yapar.",
        "def rrf_hesapla(sira_bm25, sira_dense): hibrit skor dondurur.",
        "vLLM ve PagedAttention GPU belleginde KV cache parcalanmasini onler.",
    ]

    # Motoru örnek parçalarla indeksle ve sorguyu çalıştır
    motor = BasitBM25(parcalar)
    sorgu = "rrf_hesapla fonksiyonu ne yapar"
    sonuclar = motor.skorla(sorgu)

    # Sonuçları skoru virgülden sonra 4 basamak olacak şekilde ekrana yazdır
    print(f"Sorgu: '{sorgu}'\n")
    for idx, skor in sonuclar:
        print(f"Belge {idx} | Skor: {skor:.4f} -> {parcalar[idx]}")