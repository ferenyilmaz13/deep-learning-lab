# Gradyan (Gradient) ve Gradient Descent Nedir?

## 1. Gradyan (Gradient) Nedir?
* **Matematiksel Tanım:** Çok değişkenli bir fonksiyonun en hızlı arttığı yönü ve bu artışın dikliğini (eğimini) gösteren türev vektörüdür.
* **Yapay Sinir Ağlarındaki Anlamı:** Hatayı ($Loss$) azaltmak için modelin ağırlıklarını ($W$ ve $b$) hangi yöne ve ne kadar güncellememiz gerektiğini söyleyen pusuladır.

---

## 2. Gözleri Bağlı Dağcı Benzetmesi (Gradient Descent / Gradyan İnişi)
* Sisli bir dağda gözleri bağlı bir dağcı olduğunuzu ve amacınızın en dipteki vadiye (**minimum hataya**) inmek olduğunu düşünün.
* Ayağınızla bastığınız zeminin eğimini (**gradyanı**) yoklarsınız. Zemin sağa doğru yukarı çıkıyorsa, aşağı inmek için eğimin **tersi** yönüne (sola) adım atarsınız.
* Eğim dikse büyük, düzlüğe yakınsanız küçük bir adım atarsınız.
* Modelin bu şekilde adım adım hatayı azaltma işlemine **Gradient Descent (Gradyan İnişi)** denir.

---

## 3. Koddaki (`backward`) Karşılıkları
* **`self.dW` (Ağırlık Gradyanı):** *"Hata üzerinde bu ağırlığın suçu ne kadar?"* sorusunun cevabıdır. (Örneğin değer $+0.8$ ise ağırlığı azaltmak hatayı düşürür).
* **`self.db` (Bias Gradyanı):** Bias değerini ne yöne ve ne kadar kaydırırsak hatanın azalacağını gösterir.
* **`grad_input` (Girdi Gradyanı):** Bu katmanın hesapladığı hatayı kendisinden bir önceki katmana devretmesini sağlar.