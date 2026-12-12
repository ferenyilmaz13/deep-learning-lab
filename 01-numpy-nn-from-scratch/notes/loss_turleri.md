# Kayıp (Loss) Fonksiyonları ve Türleri

**Loss (Kayıp) Fonksiyonu**, modelin ürettiği tahmin ($y_{pred}$) ile gerçek değer ($y_{true}$) arasındaki hatayı ölçer. Yapay sinir ağında geri yayılım (`backward`) süreci buradan başlar; hesaplanan ilk gradyan, son katmana iletilir.

Problemin türüne göre temelde **3 ana kategoriye** ayrılırlar:

---

## 1. Regresyon Kayıp Fonksiyonları (Sayısal Tahminler)
Ev fiyatı, hava sıcaklığı veya borsa değeri gibi sürekli sayısal değerler tahmin edilirken kullanılır.

### A. MSE (Mean Squared Error — Ortalama Kare Hatası)
* **Formül:** $L = \frac{1}{N} \sum (y_{pred} - y_{true})^2$
* **Türevi (Gradyan):** $\frac{\partial L}{\partial y_{pred}} = \frac{2}{N} (y_{pred} - y_{true})$
* **Çalışma Mantığı:** Hataların karesini alır. Bu sayede negatif ve pozitif hatalar birbirini götürmez ve **büyük hatalar karesi alındığı için çok ağır cezalandırılır** (örneğin 10 birimlik hata 100 ceza puanı getirir).
* **Avantajı / Dezavantajı:** Türevi her noktada pürüzsüz ve kolaydır; ancak verideki aykırı değerlere (*outliers*) karşı aşırı hassastır.

### B. MAE (Mean Absolute Error — Ortalama Mutlak Hata / L1 Loss)
* **Formül:** $L = \frac{1}{N} \sum |y_{pred} - y_{true}|$
* **Türevi (Gradyan):** $\pm \frac{1}{N}$ (Tahmin büyükse $+1/N$, küçükse $-1/N$)
* **Çalışma Mantığı:** Hataların karesini değil, mutlak değerini alır. Tüm hataları doğrusal olarak cezalandırır.
* **Avantajı / Dezavantajı:** Aykırı değerlerden (*outliers*) MSE kadar etkilenmez. Ancak sıfır noktasında türevi tanımsızdır ve hata büyüklüğü ne olursa olsun gradyan büyüklüğü sabit kalır (hedefe yaklaşınca adımlar küçülmez).

### C. Huber Loss (Smooth L1 Loss)
* **Çalışma Mantığı:** MSE ve MAE'nin en iyi özelliklerini birleştiren hibrit bir fonksiyondur. Hata belirli bir $\delta$ (delta) eşiğinden küçükse **MSE** gibi (karesel), büyükse **MAE** gibi (doğrusal) davranır.
* **Nerede Kullanılır?** Aykırı değerlerin bulunduğu regresyon problemlerinde ve nesne tespiti (*Object Detection*) modellerinde standarttır.

---

## 2. Sınıflandırma Kayıp Fonksiyonları (Kategori Tahminleri)
Bir e-postanın spam olup olmadığını veya bir resimdeki hayvanın türünü bulurken kullanılır. Tahminler genellikle olasılık ($0$ ile $1$ arası) cinsindendir.

### A. Binary Cross-Entropy (BCE — İkili Çapraz Entropi)
* **Formül:** $L = -\frac{1}{N} \sum \left[ y_{true} \log(y_{pred}) + (1 - y_{true}) \log(1 - y_{pred}) \right]$
* **Nerede Kullanılır?** Sadece **2 sınıfın** olduğu problemlerde (Evet/Hayır, Spam/Normal, Hasta/Sağlıklı). Genellikle çıkış katmanındaki **Sigmoid** aktivasyonu ile birlikte çalışır.
* **Çalışma Mantığı:** Model gerçekte `1` olan bir duruma `0.01` gibi çok düşük bir olasılık verirse, $\log(0.01)$ nedeniyle ceza puanı sonsuza doğru fırlar. Modeli emin ve doğru tahmin yapmaya zorlar.

### B. Categorical Cross-Entropy (CCE — Çok Sınıflı Çapraz Entropi)
* **Formül:** $L = -\sum y_{true} \log(y_{pred})$
* **Nerede Kullanılır?** **3 veya daha fazla sınıfın** olduğu problemlerde (Kedi / Köpek / Kuş veya 0-9 arası rakam tanıma). Çıkış katmanındaki **Softmax** aktivasyonu ile birlikte kullanılır.
* **Çalışma Mantığı:** Gerçek sınıf dışındaki tüm sınıflar $y_{true}=0$ olduğu için formülden düşer; sadece doğru sınıfın tahmin edilen olasılığının logaritması cezalandırılır. *(Not: Etiketler one-hot vektör yerine doğrudan `0, 1, 2` gibi tam sayı veriliyorsa buna **Sparse Categorical Cross-Entropy** denir).*

### C. Hinge Loss
* **Formül:** $L = \max(0, 1 - y_{true} \cdot y_{pred})$ *(Burada etiketler $-1$ ve $+1$'dir)*
* **Nerede Kullanılır?** Klasik **SVM (Destek Vektör Makineleri)** algoritmalarında ve maksimum marjlı sınıflandırma problemlerinde kullanılır.

---

## 3. Özel Amaçlı ve Gelişmiş Kayıp Fonksiyonları

* **KL Divergence (Kullback-Leibler Iraksaması):** İki olasılık dağılımının birbirinden ne kadar farklı olduğunu ölçer. Variational Autoencoders (VAE) ve dil modellerinin ince ayarında (RLHF) sıkça kullanılır.
* **Cosine Similarity Loss:** İki vektör arasındaki büyüklüğe değil, aralarındaki **açıya (yöne)** bakar. Yüz tanıma, metin benzerliği ve öneri sistemlerinde (Embedding karşılaştırmalarında) kullanılır.
* **Dice Loss / IoU Loss:** Görüntü segmentasyonunda (örneğin tıbbi MR görüntüsünde tümörün sınırlarını piksel piksel çizmede) tahmin edilen alan ile gerçek alanın örtüşme oranını ölçer.

---

## Özet Karşılaştırma Tablosu

| Problem Türü | Kullanılacak Loss | Çıkış Aktivasyonu |
| :--- | :--- | :--- |
| **Sayı Tahmini (Regresyon)** | MSE, MAE, Huber | Yok (`Linear`) |
| **İkili Sınıflandırma (0 veya 1)** | Binary Cross-Entropy | `Sigmoid` |
| **Çoklu Sınıflandırma (A, B, C...)** | Categorical Cross-Entropy | `Softmax` |