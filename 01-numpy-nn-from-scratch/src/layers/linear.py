import numpy as np

class Linear:
    """
    Tam Bağlantılı Katman (Fully Connected / Dense Layer).
    PyTorch'taki 'nn.Linear' veya Keras'taki 'Dense' katmanının NumPy ile 
    sıfırdan yazılmış halidir. Temel görevi Y = X * W + b işlemini yapmaktır.
    """

    def __init__(self, input_dim, output_dim):
        # Katmana girecek veri boyutu (input_dim) ve çıkacak veri boyutu (output_dim)
        self.input_dim = input_dim
        self.output_dim = output_dim

        # Ağırlıklar (W) rastgele sayılarla başlatılır ve gradyanların patlamasını/sönümlenmesini
        # önlemek için giriş boyutunun kareköküne bölünerek ölçeklenir (Xavier/He benzeri ilklendirme).
        self.W = np.random.randn(input_dim, output_dim) * np.sqrt(1.0 / input_dim)

        # Bias (b) vektörü başlangıçta sıfırlardan oluşturulur.
        self.b = np.zeros((1, output_dim))

        # Geri yayılımda (backpropagation) hesaplanacak ağırlık ve bias türevleri (gradyanlar)
        self.dW = None
        self.db = None

        # Geri yayılım sırasında türev alabilmek için ileri yayılımdaki girdiyi (X) saklayan önbellek
        self.X = None

    def forward(self, X):
        """
        İleri Yayılım (Forward Pass):
        Girdi verisini alır, doğrusal dönüşüm uygular ve bir sonraki katmana (örn. ReLU) iletir.
        """
        # Girdiyi geri yayılımda kullanmak üzere önbelleğe kaydet
        self.X = X

        # Doğrusal dönüşüm formülü: Y = X . W + b (Matris çarpımı + bias)
        Y = np.dot(X, self.W) + self.b
        return Y

    def backward(self, grad_output):
        """
        Geri Yayılım (Backward Pass):
        Sonraki katmandan veya kayıp fonksiyonundan gelen hatayı (grad_output) alır,
        zincir kuralı (chain rule) ile bu katmanın gradyanlarını hesaplar.
        """
        # 1. Ağırlıkların ne kadar güncelleneceğini bulmak için ağırlık gradyanı (dW)
        self.dW = np.dot(self.X.T, grad_output)

        # 2. Bias değerlerinin ne kadar güncelleneceğini bulmak için bias gradyanı (db)
        self.db = np.sum(grad_output, axis=0, keepdims=True)

        # 3. Hatayı kendisinden bir önceki katmana aktarabilmek için girdi gradyanı (grad_input)
        grad_input = np.dot(grad_output, self.W.T)
        return grad_input
