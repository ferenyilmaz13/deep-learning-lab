# Yapay Sinir Ağlarında Katman (Layer) Türleri

---

## 1. Veri İşleyen Katmanlar
* **Linear (Dense):** Tüm girişleri tüm çıkışlara bağlar. Tablo verileri ve temel ağlar (MLP) için kullanılır *(Biassız, Bilinear gibi alt türleri vardır)*.
* **Convolutional (`Conv1D`, `Conv2D`, `Conv3D`):** Görüntü ve video işleme için filtreler kullanarak kenar, şekil ve doku tespit eder.
* **Recurrent (`RNN`, `LSTM`, `GRU`):** Metin, ses veya borsa gibi sıralı/zaman serisi verilerinde geçmiş bilgiyi hafızada tutar.
* **Attention (`Self-Attention`, `Multi-Head Attention`):** Transformer (örn. ChatGPT) mimarisinin temelidir; kelimeler arası anlamsal ilişkiyi hesaplar.
* **Embedding:** Kelimeleri veya kategorileri yoğun sayısal vektörlere çevirir.

---

## 2. Aktivasyon Katmanları (Doğrusallığı Bozanlar)
* **ReLU, Sigmoid, Tanh, Softmax:** `Linear` katmanın düz çizgisel (doğrusal) yapısını kırarak ağın karmaşık problemleri öğrenmesini sağlar.

---

## 3. Boyut Küçültme ve Düzenlileştirme (Regularization) Katmanları
* **Pooling (`MaxPooling`, `AveragePooling`):** Görüntü boyutunu küçültüp işlem yükünü azaltır.
* **Dropout:** Eğitimde nöronları rastgele kapatarak ezberlemeyi (*overfitting*) önler.
* **Normalization (`BatchNorm`, `LayerNorm`):** Sayıları dengede tutarak eğitimi hızlandırır.

# Diğer Katmanların Linear ile İlişkisi ve Aktivasyon Katmanları

## 1. Diğer Katmanlar `Linear` Katmandan mı Türetildi?

Kısa cevap: **Matematiksel olarak evet, yapısal olarak ise "özelleştirilmiş (kısıtlanmış)" halleridir.**

`Linear` katman, evrendeki en genel doğrusal dönüşümü ($Y = X \cdot W + b$) yapar; yani **her giriş nöronunu her çıkış nöronuna** ayrı bir ağırlıkla bağlar. Diğer katmanların birçoğu aslında `Linear` katmanın bu "her şeyi herkese bağlama" savurganlığını engellemek için geliştirilmiş özel versiyonlarıdır:

* **Convolutional (`Conv2D`) Katmanı:** Aslında özel bir `Linear` katmandır. Eğer elinde $100 \times 100$'lük ($10.000$ piksellik) bir resim varsa, `Linear` katman her piksele ayrı ağırlık verir (milyonlarca parametre oluşur). `Conv2D` ise tüm pikselleri herkese bağlamak yerine sadece birbirine komşu $3 \times 3$'lük küçük bir pencereye bağlar ve aynı ağırlık matrisini resmin her yerinde ortak kullanır. Yani **ağırlık paylaşımı (weight sharing) ve yerel bağlantı kısıtı getirilmiş bir Linear katmandır.**
* **RNN / LSTM / GRU Katmanları:** İçlerinde birden fazla `Linear` katman barındıran yapılardır. Örneğin bir LSTM hücresinin içinde 4 farklı `Linear` katman (kapı/gate) bulunur. Tek farkı, önceki adımdan gelen hafızayı ($h_{t-1}$) da mevcut girdiyle ($x_t$) birleştirip aynı `Linear` işlemden geçirmesidir.
* **Attention (Dikkat) Katmanı:** İçerisinde `Query (Q)`, `Key (K)` ve `Value (V)` adında **3 adet doğrudan `Linear` katman** bulunur. Girdi verisi önce bu 3 `Linear` katmandan geçirilerek farklı temsillere dönüştürülür, ardından aralarındaki benzerlik çarpılır.
* **Embedding Katmanı:** Matematiksel olarak, tek-sıcak (*one-hot*) kodlanmış bir vektör ile çarpılan **biassız bir `Linear` katmanla birebir aynıdır**. Sadece bilgisayar belleğinde devasa sıfır matrisleriyle çarpma işlemi yapmamak için doğrudan ilgili satırı tablodan çekip getiren (*lookup table*) hızlı bir versiyonudur.

---

## 2. Aktivasyon Katmanları Neden Var ve Adım Adım Ne İşe Yarar?

### Temel Problem: "Doğrusallık Tuzağı"
Eğer bir yapay sinir ağına 100 tane `Linear` katmanı art arda koyar ve araya hiçbir aktivasyon katmanı eklemezsen, o 100 katmanlı devasa ağ matematiksel olarak **tek bir `Linear` katmana** eşittir:

$$Y = W_2(W_1X + b_1) + b_2 = (W_2W_1)X + (W_2b_1 + b_2) = W_{yeni}X + b_{yeni}$$

Aktivasyon katmanı olmazsa ağ kaç katmanlı olursa olsun dünyadaki problemleri **sadece düz çizgiler veya düzlemlerle** ayırabilir. Oysa gerçek hayat (görüntü tanıma, dil anlama, kredi riski hesaplama) karmaşık ve eğriseldir. **Aktivasyon katmanları, bu düz çizgiyi bükerek ağa karmaşık şekilleri öğrenme yeteneği kazandırır.**

### Aktivasyon Katmanlarının Adım Adım Çalışma Mantığı

Bir `Linear` katmandan çıkan sayılar ($Z = X \cdot W + b$) aktivasyon katmanına girdiğinde sırasıyla şu adımlar gerçekleşir:

#### Adım 1: İleri Yayılım (`forward`) — Filtreleme ve Sıkıştırma
`Linear` katmandan $-\infty$ ile $+\infty$ arasında herhangi bir reel sayı çıkabilir (örneğin: `-14.2`, `0.0`, `3.7`). Aktivasyon katmanı bu sayıları alır ve her birine bağımsız bir matematiksel fonksiyon uygular:

1. **ReLU (Rectified Linear Unit) — `relu.py`:**
   * **Formül:** $f(x) = \max(0, x)$
   * **Ne yapar?** Negatif sayıları acımasızca `0` yapar (nöronu kapatır/susturur), pozitif sayılara ise hiç dokunmadan olduğu gibi geçirir (`-14.2` $\rightarrow$ `0`, `3.7` $\rightarrow$ `3.7`).
   * **Neden popülerdir?** Hesaplaması çok hızlıdır ve ağdaki gereksiz nöronları susturarak (*sparsity*) modelin daha verimli öğrenmesini sağlar.

2. **Sigmoid:**
   * **Formül:** $f(x) = \frac{1}{1 + e^{-x}}$
   * **Ne yapar?** Gelen her sayıyı **$0$ ile $1$ arasına** sıkıştırır (`-14.2` $\rightarrow$ `0.0000006`, `0` $\rightarrow$ `0.5`, `3.7` $\rightarrow$ `0.975`).
   * **Nerede kullanılır?** Çıktıyı bir **olasılık** olarak yorumlamak istediğimizde (örneğin: *"Bu mail %97.5 ihtimalle spamdir"*).

3. **Tanh (Hiperbolik Tanjant):**
   * **Formül:** $f(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$
   * **Ne yapar?** Gelen sayıları **$-1$ ile $+1$ arasına** sıkıştırır.
   * **Farkı nedir?** Sigmoid'in aksine veriyi $0$ merkezli hale getirir (negatif değerler negatif kalır). Bu sayede bir sonraki katmana giden verilerin ortalaması sıfıra yakın olur ve öğrenme daha dengeli ilerler.

4. **Softmax:**
   * **Formül:** $f(x_i) = \frac{e^{x_i}}{\sum e^{x_j}}$
   * **Ne yapar?** Diğerlerinden farklı olarak sayılara tek tek değil, **katmandaki tüm sayılara birlikte** bakar. Negatifleri pozitife çevirir ve tüm çıktıların **toplamı $1.0$ (%100)** olacak şekilde oranlar.
   * **Nerede kullanılır?** Çok sınıflı sınıflandırma problemlerinin **en son katmanında** (örneğin: *"Bu resim %80 Kedi, %15 Köpek, %5 Kuş"*).

#### Adım 2: Önbellekleme (Caching)
Tıpkı `Linear` katmanda `self.X = X` yapıldığı gibi, aktivasyon katmanı da geri yayılımda türev alabilmek için kendisine giren `X` değerini (veya hesapladığı `Y` çıktısını) hafızasında tutar.

#### Adım 3: Geri Yayılım (`backward`) — Hata Geçişini Kontrol Etme
Eğitim sırasında hata (`grad_output`) geriye doğru akarken aktivasyon katmanı bir **"trafik polisi"** gibi davranır. Zincir kuralı gereği, gelen hatayı kendi türeviyle çarparak `Linear` katmana iletir:

* **Örneğin `relu.py` dosyasının `backward` metodunda şu olur:**
  * İleri yayılımda değeri pozitif olan ($x > 0$) nöronların türevi `1`'dir $\rightarrow$ Hata aynen geriye aktarılır (`grad_output * 1`).
  * İleri yayılımda değeri negatif olup sıfırlanan ($x \le 0$) nöronların türevi `0`'dır $\rightarrow$ Hata sıfırlanır ve geriye aktarılmaz (`grad_output * 0`). Yani karar sürecine katkısı olmayan nöronun ağırlıkları güncellenmez.

---