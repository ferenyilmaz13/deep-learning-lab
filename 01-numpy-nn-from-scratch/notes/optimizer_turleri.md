# Optimizer (Optimizasyon Algoritmaları) Nedir ve Türleri Nelerdir?

## 1. Optimizer (Optimizasyon Algoritması) Nedir?
* **Tanım:** Geri yayılım (`backward`) sırasında hesaplanan gradyanları ($dW, db$) kullanarak, modelin ağırlıklarını ($W, b$) hatayı en aza indirecek şekilde güncelleyen **öğrenme mekanizmasıdır**.
* **Benzetme:** Gradyan bize *"Hangi yöne gitmeliyiz?"* sorusunun cevabını veren pusuladır; **Optimizer** ise o yöne **hangi hızla, ne büyüklükte adımlarla ve nasıl bir stratejiyle yürüyeceğimize** karar veren yürüyüş tekniğidir.
* **Koddaki Karşılığı:** Katmanların içindeki ağırlıkları gezerek (`hasattr(layer, 'W')`) her birinin `.W` ve `.b` değerlerini yeni halleriyle değiştirir.

---

## 2. Temel Kavramlar (Optimizer'ların Yapı Taşları)
Modern optimizer'ların çalışma mantığını anlamak için 3 temel kavramı bilmek gerekir:
* **Learning Rate ($\eta$ — Öğrenme Oranı):** Her adımda ne kadar büyük bir güncelleme yapılacağını belirler. Çok büyük olursa hedefi ıskalar (patlar), çok küçük olursa öğrenme çok yavaş sürer.
* **Momentum (Hız / İvme — $m$):** Yokuş aşağı yuvarlanan bir top gibi, önceki adımlardaki hareket yönünü hafızasında tutarak aynı yönde hızlanmayı ve yerel çukurlara (*local minima*) takılmamayı sağlar.
* **Adaptive Learning Rate (Uyarlanabilir Öğrenme Oranı — $v$):** Her bir ağırlık parametresi için geçmiş gradyanların karesini takip ederek, sık güncellenen ağırlıklara küçük, nadir güncellenen ağırlıklara büyük adımlar attırır.

---

## 3. Optimizer Türleri (Basitten Gelişmişe)

### A. Gradient Descent (GD) ve SGD (Stochastic Gradient Descent) — `sgd.py`
En temel ve klasik optimizasyon algoritmasıdır.
* **Formül:** $W_{yeni} = W_{eski} - \eta \cdot dW$
* **Varyasyonları:**
  * **Batch GD:** Tüm veri setini tek seferde işleyip tek bir güncelleme yapar (çok yavaştır).
  * **SGD (Stokastik):** Her seferinde tek bir veri örneğine bakıp ağırlıkları günceller (hızlıdır ama çok zikzak çizer).
  * **Mini-Batch SGD:** Günümüzde standart olandır; veriyi 32, 64 veya 128'lik küçük paketler (*batch*) halinde işleyip günceller.
* **Avantajı / Dezavantajı:** Hafızada ekstra yer kaplamaz, basittir; ancak engebeli hata yüzeylerinde çok yavaş ilerler ve yerel çukurlara kolay takılır.

### B. SGD + Momentum
Klasik SGD'ye "hafıza" ve "ivme" eklenmiş halidir.
* **Çalışma Mantığı:** Önceki adımın hız vektörünü ($\beta_1 \approx 0.9$ oranında) koruyarak mevcut gradyanla birleştirir.
* **Avantajı:** Dar vadilerdeki gereksiz zikzakları sönümler ve doğru yönde çok daha hızlı ivmelenir.

### C. AdaGrad (Adaptive Gradient)
Öğrenme oranını her bir ağırlık için otomatik olarak özelleştiren ilk algoritmadır.
* **Çalışma Mantığı:** Geçmişteki tüm gradyanların karelerini toplar ve öğrenme oranını bu toplamın kareköküne böler.
* **Avantajı / Dezavantajı:** Seyrek (*sparse*) verilerde (örneğin doğal dil işlemede nadir geçen kelimelerde) harika çalışır. Ancak kareler sürekli toplandığı için payda çok büyür ve eğitimin ortasında öğrenme oranı sıfıra yaklaşarak **modelin öğrenmesi tamamen durur**.

### D. RMSProp (Root Mean Square Propagation)
AdaGrad'ın "öğrenmeyi erken durdurma" sorununu çözen algoritmadır.
* **Çalışma Mantığı:** Tüm geçmiş gradyanları sonsuza kadar toplamak yerine, **üstel hareketli ortalama** kullanarak sadece **son adımlardaki** gradyanların karelerini dikkate alır (eski gradyanları yavaşça unutur).

### E. Adam (Adaptive Moment Estimation) — `adam.py`
Günümüzde derin öğrenme projelerinin **%90'ında varsayılan olarak kullanılan** en popüler optimizer'dır (**Momentum + RMSProp** birleşimidir).
* **Çalışma Mantığı (Koddaki Adımlar):**
  1. **Birinci Moment ($m$ — Momentum):** Gradyanların üstel ortalamasını tutar ($\beta_1 = 0.9$). Hangi yöne gidileceğini yumuşatır.
  2. **İkinci Moment ($v$ — RMSProp):** Gradyanların *karelerinin* üstel ortalamasını tutar ($\beta_2 = 0.999$). Adım büyüklüğünü her parametre için ayrı ayrı ayarlar.
  3. **Bias Correction (Sapma Düzeltmesi):** Eğitim başlangıcında ($t=1, 2...$) $m$ ve $v$ değerleri sıfırdan başladığı için sıfıra yakın kalırlar. Bunu düzeltmek için $\hat{m} = \frac{m}{1 - \beta_1^t}$ ve $\hat{v} = \frac{v}{1 - \beta_2^t}$ işlemleri uygulanır.
  4. **Güncelleme:** $W = W - \eta \cdot \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}$ *(Buradaki $\epsilon = 10^{-8}$, sıfıra bölünme hatasını engeller)*.

### F. AdamW (Adam with Decoupled Weight Decay)
Modern büyük dil modellerinin (GPT, LLaMA vb.) eğitiminde standart hale gelmiş gelişmiş Adam versiyonudur.
* **Farkı Nedir?** Modelin ağırlıklarının aşırı büyümesini engelleyen ceza mekanizmasını (*L2 Regularization / Weight Decay*), gradyan hesaplamasının içine karıştırmak yerine doğrudan ağırlık güncelleme adımına ayırarak ekler. Bu sayede model çok daha iyi genelleme yapar (ezberlemez).

---

## Özet Karşılaştırma Tablosu

| Optimizer | Hız | Hafıza Kullanımı | En İyi Kullanım Alanı |
| :--- | :--- | :--- | :--- |
| **SGD** | Yavaş | Çok Düşük | Basit modeller, iyi ayarlanmış görüntü işleme ağları (ResNet vb.) |
| **RMSProp** | Hızlı | Orta | Tekrarlayan sinir ağları (RNN, LSTM) ve pekiştirmeli öğrenme |
| **Adam** | Çok Hızlı | Yüksek ($m$ ve $v$ tutar) | Genel amaçlı tüm derin öğrenme problemleri (Varsayılan tercih) |
| **AdamW** | Çok Hızlı | Yüksek | Büyük Dil Modelleri (Transformers) ve karmaşık mimariler |