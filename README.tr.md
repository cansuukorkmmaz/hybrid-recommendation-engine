# Hibrit Öneri Motoru

> English version: [README.md](README.md)

Kullanıcı davranışlarını **ve** ürün/içerik özelliklerini birlikte kullanarak kişiselleştirilmiş
öneriler üreten, farklı platformlara (e-ticaret, video/müzik platformu, haber sitesi, mobil
uygulama) REST API üzerinden entegre edilebilen, yeniden kullanılabilir bir öneri servisi.

Proje yalnızca bir model eğitmekle kalmaz; yapay zekâ bileşenini **test edilmiş, yapılandırılabilir
ve servis edilebilir bir yazılım sistemine** dönüştürür.

![Demo arayüzü](docs/demo.png)

## Öne çıkanlar

| Alan | Uygulanan |
|---|---|
| İşbirlikçi filtreleme | Item-kNN (shrinkage'lı kosinüs benzerliği) ve PureSVD matris ayrıştırma (*fold-in* ile) |
| İçerik tabanlı filtreleme | Kategori, etiket ve metin üzerinden TF-IDF; kullanıcı profili = etkileşilen ürün vektörlerinin ağırlıklı toplamı |
| Hibrit sıralama | Kullanıcı bazında min-max normalizasyon, ağırlıklı birleştirme, geçmiş uzunluğuna göre **uyarlanabilir ağırlıklar** |
| Sıralama kalitesi | MMR ile **çeşitlilik** (diversity), kategori filtresi, hariç tutma listeleri |
| Açıklanabilirlik | Her öneri için bileşen katkıları ve okunabilir gerekçe ("X'i beğenenler bunu da beğendi") |
| Gerçek zamanlılık | Yeni etkileşim, yeniden eğitim gerekmeden **anında** önerileri değiştirir |
| Soğuk başlangıç | Anonim oturum önerileri, yeni kullanıcı için popülerlik |
| Değerlendirme | Zamansal ayırma, Precision/Recall/NDCG/MAP/HitRate@K, kapsama, çeşitlilik, **soğuk başlangıç senaryosu**, test verisini sızdırmayan ağırlık ayarlama |
| Mühendislik | FastAPI, OpenAPI dokümantasyonu, API anahtarı, Docker, Linux + Windows CI, %98 test kapsamı, ruff + mypy |

## Temel tasarım kararı

Tüm modeller öneriyi **kullanıcının etkileşim vektöründen** hesaplar (kayıtlı kullanıcı
kimliğinden değil). Bu sayede:

1. yeni bir tıklama, yeniden eğitim olmadan önerileri anında değiştirir,
2. giriş yapmamış bir ziyaretçi bile baktığı birkaç ürüne göre kişisel öneri alır,
3. binlerce kullanıcı tek bir seyrek matris çarpımıyla değerlendirilir.

## Sonuçlar (özet)

`hybridrec benchmark` ile sentetik veri üzerinde (800 kullanıcı, 500 ürün, K = 10):

| Senaryo | En iyi tekil model (NDCG@10) | Hibrit (NDCG@10) | Kazanç |
|---|---:|---:|---:|
| Normal kullanıcılar | SVD 0.518 | **0.521** | +%0.5 |
| Soğuk başlangıç (yalnızca 3 etkileşim) | Item-kNN 0.160 | **0.175** | **+%9.5** |

Hibrit model her iki senaryoda da en iyi sonucu verir; asıl farkı, az etkileşimi olan
kullanıcılarda içerik benzerliğinin işbirlikçi sinyalin eksikliğini kapatmasıyla yaratır.
Ayrıntılı tablolar ve yorumlar için [README.md](README.md#results).

## Hızlı başlangıç (Windows / PowerShell)

```powershell
git clone https://github.com/cansuukorkmmaz/hybrid-recommendation-engine.git
cd hybrid-recommendation-engine
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

hybridrec generate-data      # örnek veri üretir
hybridrec benchmark          # tüm modelleri karşılaştırır -> reports/benchmark.md
hybridrec train              # modeli eğitir -> artifacts/model.joblib
hybridrec serve              # http://127.0.0.1:8000 (demo) ve /docs (API)
```

Testler: `pytest --cov`  ·  Kod kalitesi: `ruff check .` ve `mypy`

## Kendi verinizle kullanım

Bir klasöre iki CSV dosyası koymanız yeterli:

- `items.csv`: `item_id, title, categories, tags, description` (liste alanları `|` ile ayrılır)
- `interactions.csv`: `user_id, item_id, weight, timestamp`

Ardından `hybridrec train --data klasor_yolu`.

## Geliştirme ve yapay zekâ beyanı

Bu depo, **Cansu Korkmaz**'ın (Fatih Sultan Mehmet Vakıf Üniversitesi, Yapay Zekâ ve Veri
Mühendisliği) talebiyle yürütülen yapay zekâ destekli bir geliştirme oturumunda **Claude
(Anthropic'in yapay zekâ modeli) tarafından geliştirilmiştir**. Projenin hedeflerini ve
kapsamını Cansu belirlemiştir ve depoyu o yönetmektedir; kod, testler ve dokümantasyon Claude
tarafından yazılmıştır.

## Lisans

[MIT](LICENSE)
