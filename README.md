# Kekemelikte Adaptif İşitsel Geri Bildirim (AAF) Yazılım Prototipi

TÜBİTAK 2209-A projesi: **Kekemelikte Konuşma Akıcılığını Desteklemeye Yönelik Makine Öğrenmesi Tabanlı Adaptif Değiştirilmiş İşitsel Geri Bildirim (AAF) Yazılım Prototipi**

- **Proje yürütücüsü:** Fadime Cemre Gürbüzer
- **Akademik danışman:** Halime Ömrüuzun Seyrek
- **Ders:** Bilgisayar Proje I, Grup 14

## Ne yapıyor?

Klasik DAF/FAF cihazları herkese aynı ayarla ve konuşma boyunca sürekli geri bildirim verir. Bu prototip ise:

1. Mikrofondan gelen sesi her 10 ms'de bir analiz eder (son 500 ms, 160 öznitelik).
2. Bir lojistik regresyon modeliyle **takılma olasılığı** hesaplar. Genel model SEP-28k ile, kişisel model kullanıcının kendi kayıtlarıyla eğitilir.
3. Olasılık kişisel eşiği yeterince uzun süre aşarsa **DAF** (gecikmeli ses) ve **FAF** (perde kaydırma) geri bildirimini yalnızca o anda açar, akıcı konuşmada kapatır.

## Klasör yapısı

```
notebooks/            Google Colab not defterleri (model eğitimi)
  01_sep28k_indirme         SEP-28k seslerinin indirilmesi
  02_filtreleme_etiketleme  2/3 çoğunluk oyu ile etiketleme
  03_oznitelik_cikarimi     145 öznitelik
  04_model_egitimi          LR / SVM / MLP karşılaştırması (podcast dışarıda bırakma)
  04b_pencere_deneyi        0,5–3 sn pencere deneyi
  04c_sure_oznitelikleri    +15 süre özniteliği (160) → temel model v2
src/
  features.py         Ortak öznitelik kodu (eğitim ve canlı sistem aynı kodu kullanır)
  aaf_motor.py        Gerçek zamanlı DAF/FAF ses motoru
  aaf_canli.py        Model, karar kuralları, kalibrasyon ve kişisel öğrenme (komut satırı)
  aaf_arayuz.py       Grafik arayüz (CustomTkinter)
  gecikme_testi.py    Uçtan uca ses gecikmesi ölçüm aracı
```

## Kurulum (Windows)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Model dosyası `model_lr_v2.json`, `04c` not defteri çalıştırılarak üretilir ve `src/` klasörüne konur.

## Kullanım

```
python src/aaf_arayuz.py                 # grafik arayüz
python src/gecikme_testi.py olc          # kulaklık gecikmesini ölç
python src/aaf_canli.py kisisel --etiketler etiketler.txt   # kişisel öğrenme
python src/aaf_canli.py canli --mod b    # komut satırından canlı mod
```

Modlar: **Kontrol** (geri bildirim yok), **Mod A** (sabit, sürekli AAF), **Mod B** (adaptif AAF).

## Başlıca sonuçlar

| Değerlendirme | Sonuç |
|---|---|
| SEP-28k, podcast dışarıda bırakma (5 kat), LR + 160 öznitelik | AUC 0,714 ± 0,047 |
| Kişiselleştirme (4 kayıt, 37 takılma), aynı yanlış alarm sınırında | Yakalama %68 → %92, AUC 0,680 → 0,747 |
| Canlı sistem | Karar süresi ~3,3 ms, ses kesintisi yok |
| USB kulaklıkla uçtan uca gecikme | 88,2 ms (30 ms hedefi bu donanımla sağlanamadı) |

## Veri ve gizlilik

- SEP-28k veri seti (Lea vd., 2021) bu depoda paylaşılmaz; etiketler ve bağlantılar veri setinin kendi deposundan alınır.
- Kişisel ses kayıtları, etiketler ve kalibrasyon dosyaları yalnızca yerel bilgisayarda saklanır ve depoya eklenmez.

## Yapay zekâ kullanımı

Kod geliştirme ve belge hazırlamada yapay zekâ asistanlarından destek alınmıştır. Deney tasarımı, etiketleme, testler ve sonuçların doğrulanması proje ekibi tarafından yapılmıştır.
