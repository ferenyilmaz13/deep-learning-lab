# RAG Mimarisi Notlarım 
## Hibrit Arama Nedir? 
[[BM25]] ve yoğun vektör aramasını birleştirir. 
## Örnek Kod Bloğu 
Aşağıdaki fonksiyonu bölmeden tek parça tutmalıyız: 
```python 
def rrf_hesapla(sira_bm25, sira_dense, k=60): 
    # Başlık veya kod bloğu ortadan kesilmemeli 
    return (1 / (k + sira_bm25)) + (1 / (k + sira_dense))
```
