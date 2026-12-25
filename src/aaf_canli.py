"""
aaf_canli.py — İP4 / Adım 2: Olay tetiklemeli kapalı çevrim adaptif AAF

Akış (önerideki Şekil 2):
  mikrofon (48 kHz) -> [AAF motoru: DAF/FAF] -> kulaklık
        |
        +-> 16 kHz'e indirgeme -> son 500 ms -> 160 öznitelik (features.py) -> LR v2 modeli
            -> takılma olasılığı P(t) (her 10 ms) -> kontrol algoritması -> motoru aç/kapat

Kontrol kuralları (öneri 2.4.3):
  - P(t) eşiği ardışık >= 30 ms aşarsa "takılma olayı" başlar -> geri bildirim açılır (40 ms yumuşak geçiş)
    Başlangıç: DAF 50 ms, FAF -0.25 oktav.
  - Olay 300 ms'yi aşarsa parametreler kademeli olarak üst sınıra çıkar: DAF 100 ms, FAF -0.5 oktav.
  - P(t) ardışık >= 50 ms eşiğin altında kalırsa olay biter -> geri bildirim kapanır.

Modlar:  kontrol = geri bildirim yok | a = sabit AAF (hep açık) | b = adaptif (olay tetiklemeli)

Kullanım:
  1) Dosya üzerinde (kulaklık gerekmez):
       python aaf_canli.py dosya --giris kayit2.wav --mod b
     Çıktılar: adaptif_cikti.wav (işlenmiş ses), adaptif_log.csv (zaman, skor, açık/kapalı),
               adaptif_grafik.png (skor ve tetiklenme grafiği; matplotlib kuruluysa)
  2) Canlı:
       python aaf_canli.py canli --giris 16 --cikis 15 --mod b
     Komutlar: m k / m a / m b = mod değiştir | e 0.6 = eşik | s = durum | q = çıkış
"""
import argparse
import csv
import json
import os
import queue
import threading
import time

import numpy as np
from scipy.signal import firwin, lfilter

import features as F
from aaf_motor import AAFMotor, wav_oku, wav_yaz

SR_ANALIZ = F.SR                                   # 16 kHz (model bu hızda eğitildi)
PENCERE = F.WIN + (F.SEG_FRAMES - 1) * F.HOP       # 500 ms'lik 50 çerçeve için gereken örnek (8240)
SESSIZLIK_KAPISI_MS = 1500                         # son 1,5 sn'de hiç konuşma yoksa tetiklenme olmaz (konuşma öncesi/uzun ara)
KAZANC_SN = 10.0                                   # kalibrasyon yoksa: seviye son 10 sn'nin RMS'inden (yavaş uyum)


# ===================================================================== model
class Model:
    """Colab'dan dışa aktarılan LR v2: StandardScaler + lojistik regresyon (yalnızca numpy)."""

    def __init__(self, yol):
        d = json.load(open(yol, encoding='utf-8'))
        self.mu = np.array(d['mean'], np.float64)
        self.sd = np.array(d['scale'], np.float64)
        self.w = np.array(d['coef'], np.float64)
        self.b = float(d['intercept'])
        self.aki_esik = float(d['aki_esik'])
        assert len(self.w) == len(F.FEATURE_NAMES) + len(F.EK_FEATURE_NAMES), 'Model ile features.py uyumsuz'

        self.kisisel = None                       # kişisel model (kisisel modunda öğrenilir)

    def kisisel_ayarla(self, d):
        """d: {'coef': [...], 'intercept': b, 'agirlik': w}  -> P = w*P_genel + (1-w)*P_kisisel"""
        self.kisisel = (np.array(d['coef'], np.float64), float(d['intercept']), float(d['agirlik']))

    def genel(self, x):
        z = (x - self.mu) / self.sd
        return float(1.0 / (1.0 + np.exp(-(z @ self.w + self.b))))

    def olasilik(self, x):
        pg = self.genel(x)
        if self.kisisel is None:
            return pg
        wk, bk, a = self.kisisel
        pk = float(1.0 / (1.0 + np.exp(-(((x - self.mu) / self.sd) @ wk + bk))))
        return a * pg + (1.0 - a) * pk


# ===================================================================== 48k -> 16k akış indirgeme
class Indirgeyici:
    def __init__(self, sr_giris):
        if sr_giris % SR_ANALIZ:
            raise ValueError(f'Örnekleme hızı {SR_ANALIZ} Hz\'in katı olmalı (ör. 48000).')
        self.k = sr_giris // SR_ANALIZ
        self.h = firwin(63, 0.9 * (SR_ANALIZ / 2) / (sr_giris / 2))   # kenet önleyici alçak geçiren
        self.zi = np.zeros(len(self.h) - 1)
        self.faz = 0

    def __call__(self, x):
        y, self.zi = lfilter(self.h, 1.0, x, zi=self.zi)
        out = y[self.faz::self.k]
        self.faz = (self.faz - len(x)) % self.k
        return out.astype(np.float32)


# ===================================================================== skor
class Analizci:
    """Son 3 sn'lik 16 kHz tampon tutar; istendiğinde son 500 ms için takılma olasılığı hesaplar."""

    def __init__(self, model, kazanc=None):
        self.model = model
        self.kazanc = kazanc                      # kalibrasyondan gelen sabit kazanç (önerilen)
        self.tampon = np.zeros(int(KAZANC_SN * SR_ANALIZ), np.float32)
        self.dolu = 0
        self.sure_ms = []
        self.son_konusma = False
        self.son_x = None
        self._dither = (np.random.default_rng(1).normal(size=PENCERE) * 2e-5).astype(np.float32)
        # İlk çağrıdaki kütüphane hazırlık gecikmesi (JIT) canlı akışı etkilemesin diye ısınma
        Fr = F.frame_features(F.preprocess(np.random.default_rng(0).normal(size=PENCERE).astype(np.float32) * 0.01, gain=1.0))
        F.ek_vector(Fr[:F.SEG_FRAMES], model.aki_esik)

    def ekle(self, x16):
        n = len(x16)
        self.tampon = np.roll(self.tampon, -n)
        self.tampon[-n:] = x16
        self.dolu = min(len(self.tampon), self.dolu + n)

    def skor(self):
        if self.dolu < PENCERE:
            return None
        t0 = time.perf_counter()
        if self.kazanc is not None:
            kazanc = self.kazanc
        else:
            son = self.tampon[-self.dolu:]
            kazanc = F.TARGET_RMS / max(float(np.sqrt(np.mean((son - son.mean()) ** 2))), 1e-3)
        pencere = self.tampon[-PENCERE:]
        # Bazı mikrofonlar sessizlikte sesi tamamen sıfırlıyor (gürültü kapısı); eğitim verisinde böyle
        # "dijital sessizlik" yok. Çok küçük bir gürültü (dither) ekleyerek bu farkı gideriyoruz.
        pencere = pencere + self._dither[:len(pencere)]
        Fr = F.frame_features(F.preprocess(pencere, gain=kazanc))[:F.SEG_FRAMES]
        x = np.hstack([F.segment_vector(Fr), F.ek_vector(Fr, self.model.aki_esik)])
        self.son_x = x
        p = self.model.olasilik(x)
        # Son 100 ms konuşma mı? (kalibrasyonda yanlış alarm yalnızca konuşma anlarında sayılır)
        self.son_konusma = bool(Fr[-10:, F.FRAME_FEATURE_NAMES.index('log_rms')].max() >= F.SESSIZ_LOG_RMS)
        self.sure_ms.append((time.perf_counter() - t0) * 1000)
        return p


# ===================================================================== kontrol algoritması
class Kontrolcu:
    def __init__(self, motor, mod='b', esik=0.5, acma_ms=30, kapama_ms=50,
                 temel=(50.0, -0.25), ust=(100.0, -0.5), uzun_ms=300, artis_ms=300):
        self.motor, self.esik = motor, esik
        self.acma_ms, self.kapama_ms = acma_ms, kapama_ms
        self.temel, self.ust, self.uzun_ms, self.artis_ms = temel, ust, uzun_ms, artis_ms
        self.ust_sure = self.alt_sure = 0.0
        self.tetik = False
        self.olay_bas = 0.0
        self.olaylar = []                           # (başlangıç_ms, bitiş_ms)
        self.son_konusma_ms = -1e12
        self.mod_ayarla(mod)

    def mod_ayarla(self, mod):
        self.mod = mod
        if mod == 'a':
            self.motor.ayarla(daf_ms=self.temel[0], faf_oktav=self.temel[1], acik=True)
        else:
            self.motor.ayarla(daf_ms=self.temel[0], faf_oktav=self.temel[1], acik=False)
        self.tetik = False

    def guncelle(self, p, t_ms, dt_ms, konusma=True):
        if konusma:
            self.son_konusma_ms = t_ms
        if self.mod != 'b' or p is None:
            return
        # Konuşma başlamadan önceki ya da uzun aralardaki sessizlik blok değildir: tetikleme yapma.
        # (Konuşmanın içindeki sessiz bloklar, son 1,5 sn içinde konuşma olduğu için yakalanmaya devam eder.)
        if t_ms - self.son_konusma_ms > SESSIZLIK_KAPISI_MS:
            p = 0.0
        if p >= self.esik:
            self.ust_sure += dt_ms; self.alt_sure = 0.0
        else:
            self.alt_sure += dt_ms; self.ust_sure = 0.0
        if not self.tetik and self.ust_sure >= self.acma_ms:
            self.tetik, self.olay_bas = True, t_ms - self.ust_sure
        elif self.tetik and self.alt_sure >= self.kapama_ms:
            self.tetik = False
            self.olaylar.append((self.olay_bas, t_ms - self.alt_sure))
            self.motor.ayarla(daf_ms=self.temel[0], faf_oktav=self.temel[1], acik=False)
        if self.tetik:
            # Uzun olayda (>300 ms) parametreleri kademeli olarak üst sınıra çıkar
            r = np.clip((t_ms - self.olay_bas - self.uzun_ms) / self.artis_ms, 0.0, 1.0)
            # DAF 25 ms'lik adımlarla artar (her adımda yumuşak çapraz geçiş); FAF sürekli değişebilir
            daf = self.temel[0] + round(r * (self.ust[0] - self.temel[0]) / 25.0) * 25.0
            faf = self.temel[1] + r * (self.ust[1] - self.temel[1])
            self.motor.ayarla(daf_ms=daf, faf_oktav=faf, acik=True)


def ozet_yaz(kontrol, analiz, motor, toplam_ms, log):
    acik_oran = 100 * np.mean([r[2] for r in log]) if log else 0
    a = np.array(analiz.sure_ms) if analiz.sure_ms else np.zeros(1)
    sureler = [b - a_ for a_, b in kontrol.olaylar]
    print(f'\nSüre: {toplam_ms / 1000:.1f} sn | mod: {kontrol.mod.upper()} | eşik: {kontrol.esik:.3f}')
    print(f'Takılma olayı sayısı: {len(kontrol.olaylar)}'
          + (f' | ortalama olay süresi {np.mean(sureler):.0f} ms' if sureler else ''))
    print(f'Geri bildirimin açık olduğu zaman: %{acik_oran:.1f}')
    print(f'Skor hesaplama süresi (öznitelik + model): ort {a.mean():.2f} ms, %99 {np.percentile(a, 99):.2f} ms, '
          f'maks {a.max():.2f} ms (hedef < 10 ms)')
    s = motor.istatistik()
    print(f'Ses motoru blok işlemi: ort {s["ort_ms"]:.3f} ms, maks {s["maks_ms"]:.3f} ms')


def log_yaz(yol, log):
    with open(yol, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['zaman_ms', 'skor', 'geri_bildirim_acik', 'daf_ms', 'faf_oktav'])
        w.writerows(log)
    print(f'Kayıt: {yol}')


def acma_suresi(args):
    """--acma-ms verilmişse o; yoksa kalibrasyon.json'daki; o da yoksa önerideki 30 ms."""
    if args.acma_ms is not None:
        return args.acma_ms
    if args.kalibrasyon and args.kalibrasyon.endswith('.json'):
        return float(json.load(open(args.kalibrasyon, encoding='utf-8')).get('acma_ms', 30))
    return 30.0


def kalibrasyon_yukle(yol, model=None):
    """kalibrasyon.json (kalibre/kisisel modunun çıktısı) -> (kazanç, eşik); kişisel model varsa modele eklenir.
    Aynı mikrofonla alınmış WAV -> (kazanç, None)."""
    if yol.lower().endswith('.json'):
        d = json.load(open(yol, encoding='utf-8'))
        ek = ''
        if model is not None and d.get('kisisel'):
            model.kisisel_ayarla(d['kisisel'])
            ek = f', kişisel model (ağırlık genel={d["kisisel"]["agirlik"]:.2f})'
        print(f'Kalibrasyon: {yol} -> kazanç {d["kazanc"]:.2f}, kişisel eşik {d["esik"]:.3f}{ek}')
        return float(d['kazanc']), float(d['esik'])
    x, sr = wav_oku(yol)
    k = F.compute_gain(Indirgeyici(sr)(x))
    print(f'Kalibrasyon: {yol} -> kazanç {k:.2f}')
    return k, None


def esik_sec(args, kal_esik):
    if args.esik is not None:
        return args.esik
    return kal_esik if kal_esik is not None else 0.5


# ===================================================================== kalibrasyon (Adım 3)
def araliklari_oku(metin):
    """ "4-5.2, 20.1-21" -> [(4000, 5200), (20100, 21000)] (ms).
    Esnek: virgül/boşluk/noktalı virgül ayırıcı, uzun tire (–, —), ondalık virgül yerine nokta;
    tek sayı ("15") verilirse o saniyenin etrafındaki 1 sn kabul edilir."""
    import re
    metin = metin.replace('–', '-').replace('—', '-').replace(';', ',')
    out = []
    for parca in re.findall(r'\d+(?:[.]\d+)?\s*-\s*\d+(?:[.]\d+)?|\d+(?:[.]\d+)?', metin):
        if '-' in parca:
            a, b = (float(v) for v in parca.split('-'))
        else:
            a, b = float(parca) - 0.5, float(parca) + 0.5
            print(f'   not: "{parca}" tek sayı; {a:.1f}-{b:.1f} sn olarak alındı')
        if b <= a:
            raise SystemExit(f'Hatalı aralık: "{parca}" (bitiş başlangıçtan büyük olmalı)')
        out.append((a * 1000, b * 1000))
    return out


def skorla(x, sr, model, kazanc, blok=128):
    """Kaydın tamamı için her 10 ms'de skor: T (ms), P (olasılık), K (konuşma var mı)."""
    indir, analiz = Indirgeyici(sr), Analizci(model, kazanc)
    T, P, K, X = [], [], [], []
    bekleyen = 0
    for i in range(0, len(x), blok):
        x16 = indir(x[i:i + blok].astype(np.float32))
        analiz.ekle(x16)
        bekleyen += len(x16)
        while bekleyen >= F.HOP:
            bekleyen -= F.HOP
            p = analiz.skor()
            if p is not None:
                T.append((i + blok) / sr * 1000); P.append(p); K.append(analiz.son_konusma); X.append(analiz.son_x)
    skorla.son_X = np.array(X, np.float32)
    return np.array(T), np.array(P), np.array(K)


def olay_degerlendir(T, P, K, araliklar, esik, acma_ms, sr):
    """Kontrol algoritmasını skorlar üzerinde çalıştırır; yakalanan takılmaları ve yanlış olayları sayar.
    Skor son 500 ms'ye baktığı için bir takılma, bitişinden sonraki 500 ms içinde tetiklenirse de yakalanmış sayılır."""
    k = Kontrolcu(AAFMotor(sr), mod='b', esik=esik, acma_ms=acma_ms)
    for t, p, kon in zip(T, P, K):
        k.guncelle(p, t, 10.0, bool(kon))
    if k.tetik:
        k.olaylar.append((k.olay_bas, T[-1]))
    ortusur = lambda ea, eb, a, b: ea <= b + 500 and eb >= a
    yakalanan = [any(ortusur(ea, eb, a, b) for ea, eb in k.olaylar) for a, b in araliklar]
    gecikme = []
    for a, b in araliklar:
        bas = [ea for ea, eb in k.olaylar if ortusur(ea, eb, a, b)]
        if bas:
            gecikme.append(max(0.0, min(bas) - a))
    yanlis = [(ea, eb) for ea, eb in k.olaylar if not any(ortusur(ea, eb, a, b) for a, b in araliklar)]
    return k.olaylar, yakalanan, yanlis, gecikme


def rapor(baslik, dosya, x, sr, T, P, K, araliklar, esik, acma_ms, kazanc, olaylar, yakalanan, yanlis, gecikme):
    poz = np.zeros(len(T), bool)
    for a, b in araliklar:
        poz |= (T >= a) & (T <= b + 500)
    neg = K & ~poz
    konusma_sn = K.sum() * 0.01
    print(f'\n=== {baslik} ===')
    print(f'Kayıt: {dosya} ({len(x) / sr:.1f} sn, konuşma ~{konusma_sn:.1f} sn) | kazanç {kazanc:.2f}')
    print(f'Eşik: {esik:.3f} | açılma süresi: {acma_ms:.0f} ms | akıcı konuşmada skor bazında yanlış alarm: '
          f'%{100 * float((P[neg] >= esik).mean()):.1f}')
    if araliklar:
        pp, nn = P[poz & K], P[neg]
        auc = float((pp[:, None] > nn[None, :]).mean() + 0.5 * (pp[:, None] == nn[None, :]).mean()) if len(pp) and len(nn) else None
        print(f'İşaretlenen takılma: {len(araliklar)} | yakalanan: {sum(yakalanan)} (%{100 * np.mean(yakalanan):.0f})'
              + (f' | skor AUC: {auc:.3f}' if auc else '')
              + (f' | ort. tetiklenme gecikmesi: {np.mean(gecikme):.0f} ms' if gecikme else ''))
        for (a, b), y in zip(araliklar, yakalanan):
            print(f'   {a / 1000:6.1f}-{b / 1000:<6.1f} sn : {"YAKALANDI" if y else "kaçırıldı"}')
    print(f'Yanlış tetiklenme (işaretli takılma dışında): {len(yanlis)} olay '
          f'(dakikada {len(yanlis) / max(konusma_sn, 1) * 60:.1f})')


def kalibre_modu(args):
    """Kişiye özel eşik: işaretlenen takılmalar DIŞINDAKİ konuşmada yanlış alarm <= fpr olacak şekilde."""
    x, sr = wav_oku(args.giris)
    model = Model(args.model)
    kazanc = F.compute_gain(Indirgeyici(sr)(x))
    araliklar = araliklari_oku(args.takilmalar)
    if not araliklar:
        print('UYARI: --takilmalar verilmedi; kaydın tamamı akıcı kabul edilecek.')
    T, P, K = skorla(x, sr, model, kazanc, args.blok)
    poz = np.zeros(len(T), bool)
    for a, b in araliklar:
        poz |= (T >= a) & (T <= b + 500)
    neg = K & ~poz
    if neg.sum() < 50:
        raise SystemExit('Yeterli akıcı konuşma yok; daha uzun bir kayıt kullanın.')
    esik = float(np.quantile(P[neg], 1 - args.fpr))

    # Açılma süresi taraması: kısa sıçramaları elemek ile takılmayı kaçırmamak arasındaki denge
    print('\nAçılma süresi denemesi (aynı eşikle):')
    print('  açılma (ms) | yakalanan | yanlış olay')
    for acma in (30, 60, 100, 150, 200):
        _, yk, yn, _ = olay_degerlendir(T, P, K, araliklar, esik, acma, sr)
        isaret = '  <- seçili' if acma == args.acma_ms else ''
        print(f'  {acma:>11} | {sum(yk):>4}/{len(yk):<4} | {len(yn):>5}{isaret}')

    olaylar, yakalanan, yanlis, gecikme = olay_degerlendir(T, P, K, araliklar, esik, args.acma_ms, sr)
    rapor('KALİBRASYON (eşik bu kayıttan belirlendi)', args.giris, x, sr, T, P, K, araliklar, esik,
          args.acma_ms, kazanc, olaylar, yakalanan, yanlis, gecikme)
    sonuc = {'esik': float(esik), 'kazanc': float(kazanc), 'acma_ms': float(args.acma_ms),
             'fpr_hedef': float(args.fpr), 'kaynak': args.giris,
             'takilmalar_sn': [[float(a) / 1000, float(b) / 1000] for a, b in araliklar],
             'yakalanan': int(sum(yakalanan)), 'yanlis_olay': len(yanlis)}
    with open(args.kal_cikti, 'w', encoding='utf-8') as f:
        json.dump(sonuc, f, indent=1, ensure_ascii=False)
    print(f'Kaydedildi: {args.kal_cikti}')
    kalibrasyon_grafigi(args.grafik.replace('.png', '_kalibrasyon.png'), x, sr, T, P, esik, araliklar, olaylar)


def degerlendir_modu(args):
    """Bağımsız test: kalibrasyon.json'daki ayarlar HİÇ değiştirilmeden yeni bir kayıtta ölçülür."""
    if not args.kalibrasyon or not args.kalibrasyon.endswith('.json'):
        raise SystemExit('--kalibrasyon kalibrasyon.json gerekli')
    d = json.load(open(args.kalibrasyon, encoding='utf-8'))
    x, sr = wav_oku(args.giris)
    model = Model(args.model)
    if d.get('kisisel'):
        model.kisisel_ayarla(d['kisisel'])
        print(f'Kişisel model kullanılıyor (genel ağırlığı {d["kisisel"]["agirlik"]:.2f}).')
    acma = float(d.get('acma_ms', 30)) if args.acma_ms is None else args.acma_ms
    araliklar = araliklari_oku(args.takilmalar)
    T, P, K = skorla(x, sr, model, float(d['kazanc']), args.blok)
    olaylar, yakalanan, yanlis, gecikme = olay_degerlendir(T, P, K, araliklar, float(d['esik']), acma, sr)
    rapor('BAĞIMSIZ TEST (ayarlar başka kayıttan, değiştirilmedi)', args.giris, x, sr, T, P, K, araliklar,
          float(d['esik']), acma, float(d['kazanc']), olaylar, yakalanan, yanlis, gecikme)
    kalibrasyon_grafigi(args.grafik.replace('.png', '_test.png'), x, sr, T, P, float(d['esik']), araliklar, olaylar)


def kalibrasyon_grafigi(yol, x, sr, T, P, esik, araliklar, olaylar):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    ax[0].plot(np.arange(len(x)) / sr, x, lw=0.4, color='#555')
    for a, b in araliklar:
        for e in ax:
            e.axvspan(a / 1000, b / 1000, color='#2E8B57', alpha=0.25)
    for a, b in olaylar:
        ax[0].axvspan(a / 1000, b / 1000, ymin=0.0, ymax=0.15, color='#D1495B', alpha=0.9)
    ax[0].set_title('Yeşil: sizin işaretlediğiniz takılmalar | Kırmızı şerit: sistemin tetiklendiği anlar')
    ax[1].plot(T / 1000, P, lw=1, color='#1F4E79', label='P(t)')
    ax[1].axhline(esik, color='#D1495B', ls='--', lw=1, label=f'Kişisel eşik ({esik:.2f})')
    ax[1].set_ylim(0, 1); ax[1].set_xlabel('Zaman (sn)'); ax[1].legend(loc='upper right')
    plt.tight_layout(); plt.savefig(yol, dpi=130); plt.close(fig)
    print(f'Grafik: {yol}')


# ===================================================================== kişisel öğrenme (Adım 3b, öneri 2.4.2)
# Genel modelin ağırlığı: 1 = yalnız genel model, 0 = yalnız kişisel model
AGIRLIKLAR = [(1.0, 'Genel model'), (0.7, 'Karma (genel %70)'), (0.5, 'Karma (genel %50)'),
              (0.3, 'Karma (genel %30)'), (0.0, 'Kişisel model')]


def etiketleri_oku(yol):
    """etiketler.txt: her satır  'kayit.wav: 2-3, 5-6'  ( # ile başlayan satırlar atlanır )"""
    kayitlar = []
    for satir in open(yol, encoding='utf-8-sig'):
        satir = satir.strip()
        if not satir or satir.startswith('#') or ':' not in satir:
            continue
        dosya, aralik = satir.split(':', 1)
        dosya = dosya.strip()
        if not os.path.exists(dosya):
            raise SystemExit(f'etiketler.txt: "{dosya}" bulunamadı (dosya adını ve klasörü kontrol edin)')
        araliklar = araliklari_oku(aralik)
        print(f'  {dosya}: ' + ', '.join(f'{a / 1000:g}-{b / 1000:g}' for a, b in araliklar))
        kayitlar.append((dosya, araliklar))
    return kayitlar


def pencere_etiketleri(T, K, araliklar):
    """Her 500 ms pencere ([T-500, T]) için: 1 = takılma (bir aralıkla >= 250 ms örtüşüyor),
    0 = akıcı konuşma (hiçbir aralığa yakın değil), -1 = belirsiz kenar (eğitime ve teste alınmaz)."""
    y = np.full(len(T), -1)
    ortusme = np.zeros(len(T))
    yakin = np.zeros(len(T), bool)
    for a, b in araliklar:
        ortusme = np.maximum(ortusme, np.clip(np.minimum(T, b) - np.maximum(T - 500, a), 0, None))
        yakin |= (T >= a - 250) & (T - 500 <= b + 250)
    y[ortusme >= 250] = 1
    y[K & ~yakin] = 0
    return y


def kisisel_modu(args):
    import warnings
    warnings.filterwarnings('ignore', category=FutureWarning)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    kayitlar = etiketleri_oku(args.etiketler)
    if len(kayitlar) < 2:
        raise SystemExit('En az 2 etiketli kayıt gerekli (önerilen: 4). etiketler.txt dosyasını kontrol edin.')
    model = Model(args.model)
    veri = []
    print('Kayıtlar işleniyor...')
    for dosya, araliklar in kayitlar:
        x, sr = wav_oku(dosya)
        kazanc = F.compute_gain(Indirgeyici(sr)(x))
        T, Pg, K = skorla(x, sr, model, kazanc, args.blok)
        X = skorla.son_X.astype(np.float64)
        y = pencere_etiketleri(T, K, araliklar)
        veri.append(dict(dosya=dosya, araliklar=araliklar, T=T, Pg=Pg, K=K,
                         Z=(X - model.mu) / model.sd, y=y, sr=sr, kazanc=kazanc))
        print(f'  {dosya}: {len(araliklar)} takılma | {int((y == 1).sum())} takılma penceresi, '
              f'{int((y == 0).sum())} akıcı pencere')

    def egit(kume):
        Z = np.vstack([v['Z'][v['y'] >= 0][::3] for v in kume])          # komşu pencereler çok benzer: 3'te 1
        y = np.concatenate([v['y'][v['y'] >= 0][::3] for v in kume])
        lr = LogisticRegression(C=args.C, class_weight='balanced', max_iter=3000).fit(Z, y)
        return lr.coef_[0], float(lr.intercept_[0])

    def birlesik(v, wk, bk, a):
        pk = 1.0 / (1.0 + np.exp(-(v['Z'] @ wk + bk)))
        return a * v['Pg'] + (1.0 - a) * pk

    ESIK_Q = (0.80, 0.85, 0.90, 0.95, 0.97)          # eşik adayları: eğitim akıcı skorlarının yüzdelikleri
    ACMA = (60, 100, 150, 200, 300)                   # açılma süresi adayları (ms)

    def ayar_sec(kume, a, wk, bk):
        """Yalnızca EĞİTİM kayıtlarında: dakikada en fazla `yanlis_hedef` yanlış tetiklenmeyle en çok takılma
        yakalayan (eşik, açılma süresi). Hiçbiri sınırı tutmazsa en az yanlış tetiklenen seçilir."""
        neg = np.concatenate([birlesik(v, wk, bk, a)[v['y'] == 0] for v in kume])
        P_k = [birlesik(v, wk, bk, a) for v in kume]
        dk = sum(v['K'].sum() for v in kume) * 0.01 / 60
        adaylar = []
        for q in ESIK_Q:
            esik = float(np.quantile(neg, q))
            for acma in ACMA:
                yak = top = yan = 0
                for v, P in zip(kume, P_k):
                    _, yk, yn, _ = olay_degerlendir(v['T'], P, v['K'], v['araliklar'], esik, acma, v['sr'])
                    yak += sum(yk); top += len(yk); yan += len(yn)
                adaylar.append((yak / max(top, 1), yan / max(dk, 1e-6), esik, acma))
        uygun = [c for c in adaylar if c[1] <= args.yanlis_hedef]
        if uygun:
            return max(uygun, key=lambda c: (c[0], -c[1]))[2:]
        return min(adaylar, key=lambda c: (c[1], -c[0]))[2:]

    # Bağımsız test: her kayıt sırayla dışarıda bırakılır; kişisel model, eşik ve açılma süresi KALAN kayıtlardan
    sonuc = {a: [] for a, _ in AGIRLIKLAR}
    for i, test in enumerate(veri):
        egitim = [v for j, v in enumerate(veri) if j != i]
        wk, bk = egit(egitim)
        for a, _ in AGIRLIKLAR:
            esik, acma = ayar_sec(egitim, a, wk, bk)
            P = birlesik(test, wk, bk, a)
            _, yk, yn, gec = olay_degerlendir(test['T'], P, test['K'], test['araliklar'], esik, acma, test['sr'])
            m = test['y'] >= 0
            auc = roc_auc_score(test['y'][m], P[m]) if len(set(test['y'][m])) == 2 else np.nan
            sonuc[a].append(dict(yak=sum(yk), top=len(yk), yanlis=len(yn), dk=test['K'].sum() * 0.01 / 60,
                                 auc=auc, gec=gec, acma=acma))
        print(f'  test {i + 1}/{len(veri)} tamam ({test["dosya"]})')

    print(f'\n=== BAĞIMSIZ TEST: her kayıt sırayla test edildi, diğer {len(veri) - 1} kayıttan öğrenildi ===')
    print(f'(adil karşılaştırma: her yöntemin eşiği, eğitim kayıtlarında dakikada en fazla '
          f'{args.yanlis_hedef:g} yanlış tetiklenme olacak şekilde seçildi)')
    print(f'  {"Yöntem":<22} | {"yakalanan":>13} | {"yanlış olay/dk":>14} | {"AUC":>5} | {"gecikme":>8}')
    ozet = {}
    for a, ad in AGIRLIKLAR:
        r = sonuc[a]
        yak, top = sum(d['yak'] for d in r), sum(d['top'] for d in r)
        yanlis_dk = sum(d['yanlis'] for d in r) / max(sum(d['dk'] for d in r), 1e-6)
        auc = float(np.nanmean([d['auc'] for d in r]))
        gec = [g for d in r for g in d['gec']]
        ozet[a] = (yak / max(top, 1), yanlis_dk, auc)
        print(f'  {ad:<22} | {yak:>3}/{top:<3} (%{100 * yak / max(top, 1):3.0f}) | {yanlis_dk:>14.1f} | {auc:5.3f} | '
              f'{(f"{np.mean(gec):.0f} ms") if gec else "-":>8}')

    # Seçim: test kayıtlarında en dengeli sonuç = yakalama oranı - yanlış alarm cezası (dakikada 1 yanlış = %1);
    # eşitlikte genel modele yakın olan (daha sade) tercih edilir
    puan = lambda a: ozet[a][0] - 0.01 * ozet[a][1]
    secilen = max((a for a, _ in AGIRLIKLAR), key=lambda a: (round(puan(a), 3), a))
    ad = dict(AGIRLIKLAR)[secilen]
    print(f'\nSeçilen yöntem: {ad} | yakalama %{100 * ozet[secilen][0]:.0f}, yanlış {ozet[secilen][1]:.1f}/dk, '
          f'AUC {ozet[secilen][2]:.3f}  (genel model: %{100 * ozet[1.0][0]:.0f}, {ozet[1.0][1]:.1f}/dk, AUC {ozet[1.0][2]:.3f})')

    # Nihai: tüm kayıtlarla kişisel model + aynı kuralla eşik ve açılma süresi
    wk, bk = egit(veri)
    esik, acma = ayar_sec(veri, secilen, wk, bk)
    kazanc = float(np.median([v['kazanc'] for v in veri]))
    d = {'esik': esik, 'kazanc': kazanc, 'acma_ms': float(acma), 'yanlis_hedef_dk': float(args.yanlis_hedef),
         'kaynak': [v['dosya'] for v in veri],
         'kisisel': {'coef': wk.tolist(), 'intercept': bk, 'agirlik': float(secilen)} if secilen < 1.0 else None,
         'bagimsiz_test': {dict(AGIRLIKLAR)[a]: {'yakalama': round(ozet[a][0], 3), 'yanlis_olay_dk': round(ozet[a][1], 2),
                                                 'auc': round(ozet[a][2], 3)} for a, _ in AGIRLIKLAR}}
    with open(args.kal_cikti, 'w', encoding='utf-8') as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
    print(f'Kaydedildi: {args.kal_cikti}  (eşik {esik:.3f}, açılma {acma} ms, kazanç {kazanc:.2f})'
          f' -> dosya/canlı modda --kalibrasyon {args.kal_cikti}')


# ===================================================================== dosya modu
def dosya_modu(args):
    x, sr = wav_oku(args.giris)
    model = Model(args.model)
    motor = AAFMotor(sr)
    kontrol = Kontrolcu(motor, mod=args.mod)
    # Dosyada kalibrasyon: seviye kazancı dosyanın tamamından bir kez hesaplanır (eğitimdeki klip normalizasyonu gibi)
    if args.kalibrasyon:
        kazanc, kal_esik = kalibrasyon_yukle(args.kalibrasyon, model)
    else:
        kazanc, kal_esik = F.compute_gain(Indirgeyici(sr)(x)), None
    kontrol.esik = esik_sec(args, kal_esik)
    kontrol.acma_ms = acma_suresi(args)
    indir, analiz = Indirgeyici(sr), Analizci(model, kazanc)
    B, adim16 = args.blok, F.HOP
    cikti, log, bekleyen = [], [], 0
    for i in range(0, len(x), B):
        blok = x[i:i + B].astype(np.float32)
        cikti.append(motor.isle(blok))
        x16 = indir(blok)
        analiz.ekle(x16)
        bekleyen += len(x16)
        while bekleyen >= adim16:                 # her 10 ms bir skor
            bekleyen -= adim16
            t_ms = (i + len(blok)) / sr * 1000
            p = analiz.skor()
            kontrol.guncelle(p, t_ms, 10.0, analiz.son_konusma)
            if p is not None:
                log.append((round(t_ms, 1), round(p, 4), int(motor.acik),
                            round(motor.hedef_daf / sr * 1000, 1), round(float(np.log2(motor.oran)), 3)))
    if kontrol.tetik:
        kontrol.olaylar.append((kontrol.olay_bas, len(x) / sr * 1000))
    y = np.concatenate(cikti)
    tepe = float(np.abs(y).max())
    # Dinleme kopyası: kısık kayıtlar rahat dinlensin diye seviye yükseltilir (analizi etkilemez)
    wav_yaz(args.cikti, y * (0.9 / tepe) if tepe > 0 else y, sr)
    print(f'İşlenmiş ses: {args.cikti}' + (f'  (dinleme için {0.9 / tepe:.0f} kat yükseltildi)' if 0 < tepe < 0.3 else ''))
    log_yaz(args.log, log)
    ozet_yaz(kontrol, analiz, motor, len(x) / sr * 1000, log)
    grafik_ciz(args.grafik, x, sr, log, kontrol)


def grafik_ciz(yol, x, sr, log, kontrol):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('(Grafik için: pip install matplotlib)')
        return
    L = np.array(log)
    fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    t = np.arange(len(x)) / sr
    ax[0].plot(t, x, lw=0.4, color='#555')
    for a, b in kontrol.olaylar:
        ax[0].axvspan(a / 1000, b / 1000, color='#D1495B', alpha=0.25)
        ax[1].axvspan(a / 1000, b / 1000, color='#D1495B', alpha=0.15)
    ax[0].set_ylabel('Ses'); ax[0].set_title('Kırmızı alanlar: geri bildirimin açıldığı takılma olayları')
    if len(L):
        ax[1].plot(L[:, 0] / 1000, L[:, 1], lw=1, color='#1F4E79', label='Takılma olasılığı P(t)')
    ax[1].axhline(kontrol.esik, color='#D1495B', ls='--', lw=1, label=f'Eşik ({kontrol.esik:.2f})')
    ax[1].set_ylim(0, 1); ax[1].set_xlabel('Zaman (sn)'); ax[1].set_ylabel('P(t)'); ax[1].legend(loc='upper right')
    plt.tight_layout(); plt.savefig(yol, dpi=130); plt.close(fig)
    print(f'Grafik: {yol}')


# ===================================================================== canlı mod
def canli_modu(args):
    import sounddevice as sd
    model = Model(args.model)
    motor = AAFMotor(args.sr)
    kontrol = Kontrolcu(motor, mod=args.mod)
    kazanc, kal_esik = kalibrasyon_yukle(args.kalibrasyon, model) if args.kalibrasyon else (None, None)
    kontrol.esik = esik_sec(args, kal_esik)
    kontrol.acma_ms = acma_suresi(args)
    if kazanc is None:
        print('UYARI: Kalibrasyon kaydı verilmedi; ses seviyesi son 10 sn\'den uyarlanacak (ilk saniyelerde kararsız olabilir).')
    indir, analiz = Indirgeyici(args.sr), Analizci(model, kazanc)
    kuyruk = queue.Queue(maxsize=2000)
    log, durum = [], {'kesinti': 0, 'calis': True, 'ornek': 0, 'gecikme_atla': 0}

    def callback(indata, outdata, frames, t, status):
        if status:
            durum['kesinti'] += 1
        blok = indata[:, 0].copy()
        outdata[:] = motor.isle(blok)[:, None]
        try:
            kuyruk.put_nowait(blok)
        except queue.Full:
            pass

    def analiz_dongusu():
        bekleyen = 0
        while durum['calis']:
            try:
                blok = kuyruk.get(timeout=0.2)
            except queue.Empty:
                continue
            durum['ornek'] += len(blok)
            x16 = indir(blok)
            analiz.ekle(x16)
            bekleyen += len(x16)
            if bekleyen >= F.HOP:
                adim = bekleyen // F.HOP
                bekleyen -= adim * F.HOP
                if kuyruk.qsize() > 8:            # analiz geride kaldıysa ara skorları atla, en güncele geç
                    durum['gecikme_atla'] += 1
                    continue
                t_ms = durum['ornek'] / args.sr * 1000
                p = analiz.skor()
                kontrol.guncelle(p, t_ms, 10.0 * adim, analiz.son_konusma)
                if p is not None:
                    log.append((round(t_ms, 1), round(p, 4), int(motor.acik),
                                round(motor.hedef_daf / args.sr * 1000, 1), round(float(np.log2(motor.oran)), 3)))

    th = threading.Thread(target=analiz_dongusu, daemon=True)
    extra = sd.WasapiSettings(exclusive=True) if args.wasapi_ozel else None
    with sd.Stream(samplerate=args.sr, blocksize=args.blok, device=(args.giris, args.cikis),
                   channels=(1, args.cikis_kanal), dtype='float32', latency='low',
                   extra_settings=extra, callback=callback) as st:
        th.start()
        gi, co = st.latency
        print(f'Akış açık. Sürücü gecikmesi: {(gi + co) * 1000:.1f} ms. Mod: {kontrol.mod.upper()}, eşik {kontrol.esik}.')
        print('Komutlar: m k / m a / m b = mod | e 0.6 = eşik | s = durum | q = çıkış')
        while True:
            try:
                k = input('> ').strip().split()
            except EOFError:
                break
            if not k:
                continue
            if k[0] == 'q':
                break
            elif k[0] == 'm' and len(k) > 1 and k[1] in ('k', 'a', 'b'):
                kontrol.mod_ayarla({'k': 'kontrol', 'a': 'a', 'b': 'b'}[k[1]]); print('Mod:', kontrol.mod.upper())
            elif k[0] == 'e' and len(k) > 1:
                kontrol.esik = float(k[1]); print('Eşik:', kontrol.esik)
            elif k[0] == 's':
                son = log[-1] if log else None
                print(f'Son skor: {son[1] if son else "-"} | olay: {len(kontrol.olaylar)} | '
                      f'kesinti: {durum["kesinti"]} | atlanan analiz: {durum["gecikme_atla"]}')
            else:
                print('Bilinmeyen komut.')
    durum['calis'] = False
    th.join(timeout=1)
    log_yaz(args.log, log)
    ozet_yaz(kontrol, analiz, motor, durum['ornek'] / args.sr * 1000, log)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('calisma', choices=['kalibre', 'kisisel', 'degerlendir', 'dosya', 'canli'])
    p.add_argument('--giris', help='dosya: WAV yolu | canlı: mikrofon cihaz no')
    p.add_argument('--cikis', type=int, default=None, help='canlı: kulaklık cihaz no')
    p.add_argument('--cikis-kanal', type=int, default=1)
    p.add_argument('--mod', choices=['kontrol', 'a', 'b'], default='b')
    p.add_argument('--esik', type=float, default=None, help='takılma olasılığı eşiği (verilmezse kalibrasyondan, yoksa 0.5)')
    p.add_argument('--model', default='model_lr_v2.json')
    p.add_argument('--kalibrasyon', default=None, help='kalibrasyon.json (önerilen) veya aynı mikrofonla alınmış WAV')
    p.add_argument('--takilmalar', default='', help='kalibre: takıldığınız aralıklar (sn), ör. "4-5.2, 20.1-21"')
    p.add_argument('--fpr', type=float, default=0.10, help='kalibre: izin verilen yanlış alarm oranı (öneri: 0.10)')
    p.add_argument('--kal-cikti', default='kalibrasyon.json')
    p.add_argument('--etiketler', default='etiketler.txt', help='kisisel: her satır "kayit.wav: 2-3, 5-6"')
    p.add_argument('--yanlis-hedef', type=float, default=10.0,
                   help='kisisel: dakikada izin verilen en fazla yanlış tetiklenme (adil karşılaştırma için)')
    p.add_argument('--C', type=float, default=0.05, help='kisisel: kişisel modelin düzenlileştirmesi (küçük = daha sade)')
    p.add_argument('--acma-ms', type=float, default=None,
                   help='skor eşiği bu kadar süre aşılınca geri bildirim açılır (öneri: 30; kalibre varsayılanı 30)')
    p.add_argument('--cikti', default='adaptif_cikti.wav')
    p.add_argument('--log', default='adaptif_log.csv')
    p.add_argument('--grafik', default='adaptif_grafik.png')
    p.add_argument('--sr', type=int, default=48000)
    p.add_argument('--blok', type=int, default=128)
    p.add_argument('--wasapi-ozel', action='store_true')
    args = p.parse_args()
    if args.calisma == 'kalibre':
        if args.acma_ms is None:
            args.acma_ms = 30.0
        kalibre_modu(args)
    elif args.calisma == 'degerlendir':
        degerlendir_modu(args)
    elif args.calisma == 'kisisel':
        if args.acma_ms is None:
            args.acma_ms = 100.0
        kisisel_modu(args)
    elif args.calisma == 'dosya':
        dosya_modu(args)
    else:
        args.giris = int(args.giris) if args.giris is not None else None
        canli_modu(args)


if __name__ == '__main__':
    main()
