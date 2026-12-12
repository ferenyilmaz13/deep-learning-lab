import hashlib  
from pathlib import Path
# Dosya yollarını işletim sisteminden bağımsız yönetmek için kullanıyoruz bu kütüphaneleri

def dosya_hash_hesapla(dosya_yolu : Path) -> str: # Her dosya için benzersiz bir ID üretir.
    icerik = dosya_yolu.read_bytes()  
    return hashlib.sha256(icerik).hexdigest() 

def markdown_parcala(metin : str) -> list[dict]:
    parcalar = [] # Üretilen her anlamlı bilgi ve başlıklar burada toplanacak
    aktif_baslik = "Genel" # Dosya başında henüz `#` başlığı yoksa metnin sahipsiz kalmaması için varsayılan bir başlık tutar.
    tampon_satirlar = [] # Bir sonraki başlığı görene kadar okunan satırları biriktirdiğimiz geçici liste.
    kod_blogu_icinde = False # Şuan bir kod bloğunda olup olmadığımızı takip ederiz.

    for satir in metin.splitlines():
        if satir.strip().startswith("'''"): # Kod bloğu içerisindeyiz
            kod_blogu_icinde = not kod_blogu_icinde
            tampon_satirlar.append(satir)
            continue

        if not kod_blogu_icinde and satir.startswith("#"): # Başlık içerisindeyiz
            if tampon_satirlar:
                parcalar.append({
                    "baslik" : aktif_baslik,
                    "icerik" : "\n".join(tampon_satirlar).strip()
                })
                tampon_satirlar = []
            aktif_baslik = satir.strip()
        else: # Normal bir metin içerisindeyiz
            tampon_satirlar.append(satir) 

    if tampon_satirlar: # Son başlığın altındaki bilgileri de içeriğe dahil eder.
        parcalar.append({
            "baslik" : aktif_baslik,
            "icerik" : "\n".join(tampon_satirlar).strip()
        })
    return [p for p in parcalar if p["icerik"]] # İki başlık arka arkaya geldiğinde (örneğin `# RAG Mimarisi Notlarım` hemen altında `## Hibrit Arama Nedir?` olduğunda) içi boş kalan parçaları temizler.

# Test Kodu

if __name__ == "__main__":
    not_yolu = Path("test_not.md")
    dosya_hash = dosya_hash_hesapla(not_yolu)
    print(f"Dosya SHA-256 Hash: {dosya_hash[:16]}...\\n")
    
    ham_metin = not_yolu.read_text(encoding="utf-8")
    sonuclar = markdown_parcala(ham_metin)

    for i, parca in enumerate(sonuclar, 1):
        print(f"--- Parça {i} [{parca['baslik']}] ---")
        print(parca["icerik"])
        print()


