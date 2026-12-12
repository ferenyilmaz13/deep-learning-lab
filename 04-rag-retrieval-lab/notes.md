# RAG (Retrieval-Augmented Generation) Çalışma Notları

## 1. RAG Nedir ve Neden Kullanılır?
* **Nedir?** Büyük Dil Modellerinin (LLM) kendi ağırlıklarında tuttuğu parametrik belleği, harici bir belge indeksinden oluşan parametrik olmayan bellekle birleştiren hibrit mimaridir.
* **Ne için kullanılır?** LLM'lerin yalnızca ön eğitim verisine dayanması nedeniyle yaşadığı halüsinasyon (bilgi uydurma) ve güncel olmayan bilgi sorunlarını çözmek için kullanılır.
* **Nasıl çalışır?** Kullanıcı sorusu geldiğinde önce harici bilgi tabanından ilgili belge parçaları getirilir (*Retrieval*), ardından bu parçalar orijinal soruyla birleştirilerek LLM'e verilir ve kaynağa dayalı yanıt üretilir (*Generation*). Modeli yeniden eğitmeye gerek kalmadan yalnızca harici indeksi değiştirerek (*hot-swapping*) sistemin bilgisi güncellenebilir.

---

## 2. İndeksleme, Akıllı Parçalama ve Hash Kontrolü (`markdown_chunker.py`)
* **Nedir?** PDF, Markdown veya Word gibi ham belgelerin temizlenip küçük metin parçalarına (*chunk*) bölünmesi ve değişikliklerin takip edilmesi sürecidir.
* **Ne için kullanılır?**
  * Belgeleri LLM'in bağlam penceresine sığdırmak ve gereksiz gürültüyü azaltmak için kullanılır.
  * Sabit token boyutlarıyla (ör. `100`, `256`, `512`) kesme yapıldığında cümleler veya kod blokları ortadan bölünebileceği için anlamsal bütünlüğü korumak adına akıllı parçalama gerekir.
* **Nasıl çalışır?**
  * **Özel Markdown Parçalayıcı:** `#`, `##`, `###` başlık hiyerarşisini, `[[wikilinks]]` bağlantılarını ve ```` ``` ```` kod bloklarını bayrak (*flag*) mantığıyla korur; kod bloğu içindeki `#` yorum satırlarını başlık sanıp kodu bölmez.
  * **Artımlı İndeksleme (*Incremental Indexing*) ve SHA-256:** `watchdog` dosya değişikliklerini dinlediğinde dosyanın SHA-256 hash özetini kontrol eder; içerik gerçekten değişmemişse işlem yapmaz, değişmişse yalnızca o dosyaya ait eski parçaları ve vektörleri silip yenilerini ekler.

---

## 3. Seyrek Arama: BM25 (`bm25_sparse.py`)
* **Nedir?** Kelime örtüşmesine dayalı klasik bir seyrek arama (*sparse retrieval*) ve skorlama algoritmasıdır.
* **Ne için kullanılır?** Anlamsal vektör aramasının tek başına kaçırabildiği birebir teknik terimleri, fonksiyon adlarını (`rrf_hesapla`), proje isimlerini ve nadir varlıkları yüksek doğrulukla yakalamak için kullanılır.
* **Nasıl çalışır?** Metinleri küçük harfe çevirip noktalama işaretlerinden ayırarak (*tokenize*) iki temel bileşeni çarpar:
  * **TF (*Term Frequency*):** Aranan kelimenin belgede kaç kez geçtiğine bakar; $k_1$ doygunluk katsayısıyla aynı kelimenin aşırı tekrarının puanı sonsuza çıkarmasını engeller.
  * **IDF (*Inverse Document Frequency*):** Tüm belgelerde sık geçen sıradan kelimelere (`"ve"`, `"bir"`) düşük puan, yalnızca birkaç belgede geçen nadir kelimelere yüksek puan verir; $b$ katsayısıyla da uzun belgelerin haksız avantaj kazanmasını dengeler.

---

## 4. Yoğun Vektör Araması (Dense Search) ve Kosinüs Benzerliği (`dense_ve_rrf.py`)
* **Nedir?** Metinleri anlamsal özelliklerini taşıyan sayısal vektörlere (*embedding*) dönüştürerek yapılan benzerlik aramasıdır.
* **Ne için kullanılır?** Sorgudaki kelimeler belgede birebir geçmese bile (örneğin `"uydurma sorunu"` ile `"halüsinasyon"`) eş anlamlıları ve anlamsal bağlamı yakalamak için kullanılır.
* **Nasıl çalışır?** İndeksleme sırasında belgeler bir embedding modeliyle vektör matrisine çevrilir; sorgu geldiğinde sorgu da aynı modelle vektörleştirilir ve **Kosinüs Benzerliği** (vektörler arasındaki açıya dayalı matris çarpımı) veya MIPS ile en yakın *Top-K* parça bulunur.

---

## 5. Hibrit Arama ve RRF — Reciprocal Rank Fusion (`dense_ve_rrf.py`)
* **Nedir?** Seyrek arama (BM25) ile yoğun vektör aramasının (Dense Search) sonuçlarını tek bir sıralamada birleştiren yöntemdir.
* **Ne için kullanılır?** BM25'in kelime kesinliği ile Dense Search'ün anlamsal kavrayışını bir araya getirerek farklı sorgu tiplerinde yüksek dayanıklılık sağlamak için kullanılır.
* **Nasıl çalışır?** BM25 skorları ile Kosinüs Benzerliği skorları farklı ölçeklerde olduğu için doğrudan toplanmaz. RRF, skorların kendisine değil sıralamadaki yerlerine bakar ve her iki listedeki sıralamayı şu formülle birleştirir:

$$\text{RRF Skoru} = \frac{1}{k + \text{Sıra}_{\text{BM25}}} + \frac{1}{k + \text{Sıra}_{\text{Dense}}} \quad (k=60)$$

Bu birleştirme sonucunda en iyi adaylar (örneğin ilk 20 parça) bir sonraki aşamaya aktarılır.

---

## 6. Post-Retrieval: Cross-Encoder Reranking ve "Lost in the Middle" (`reranker_ve_metrik.py`)
* **Nedir?** Hibrit aramadan dönen aday parçaların, LLM'e gönderilmeden önce yeniden puanlanıp elenmesi işlemidir.
* **Ne için kullanılır?**
  * Çok fazla belgeyi doğrudan LLM'e vermek yanıt kalitesini artırmaz; aksine gürültüyü artırır ve modellerin uzun metinlerin ortasındaki bilgileri unuttuğu *"Lost in the middle"* sorununa yol açar.
  * Reranker hem bir iyileştirici hem de filtre görevi görerek en alakalı parçaları en başa taşır ve aday havuzunu daraltır.
* **Nasıl çalışır?** İlk aşamada hızlıca çekilen aday havuzu (ör. ilk 20 aday), sorgu ve belgeyi birlikte inceleyen bir **Cross-Encoder Reranker** katmanından geçirilir ve en alakalı ilk 3–5 parça seçilerek LLM'e verilir.

---

## 7. Değerlendirme Metrikleri ve RAG Yetenekleri (`reranker_ve_metrik.py`)
* **Nedir?** Kurulan RAG sisteminin doğru belgeyi bulma (*Retrieval Quality*) ve doğru yanıt üretme (*Generation Quality*) başarısını ölçen standartlardır.

### Temel Metrikler
* **Recall@K & Hit Rate:** Doğru belgenin ilk $K$ sonuç içinde yer alıp almadığını ölçer.
* **MRR (*Mean Reciprocal Rank*):** Doğru belgenin kaçıncı sırada geldiğini ($1/\text{sıra}$) ölçerek sıralama kalitesini puanlar.
* **3 Kalite Skoru (RAGAS, ARES, TruLens):**
  * *Context Relevance:* Bağlamın soruya odağı.
  * *Answer Faithfulness:* Yanıtın bağlama sadakati.
  * *Answer Relevance:* Yanıtın soruyu hedeflemesi.

### 4 Kritik RAG Yeteneği
* **Noise Robustness:** Soruyla ilgili görünüp bilgi içermeyen gürültülü belgeleri yönetebilme.
* **Negative Rejection:** Getirilen belgelerde yanıt yoksa uydurmak yerine yanıt vermeyi reddetme.
* **Information Integration:** Karmaşık sorular için birden çok belgeden bilgi sentezleme.
* **Counterfactual Robustness:** Belgelerdeki çelişkili veya bilinen yanlış bilgileri ayırt edebilme.