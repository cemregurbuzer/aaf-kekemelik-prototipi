"""
aaf_motor.py — İP4 / Adım 1: Gerçek zamanlı AAF ses motoru (DAF + FAF)

Mikrofon sesini blok blok işleyip kulaklığa verir:
  - DAF (Gecikmeli İşitsel Geri Bildirim): ses `daf_ms` kadar geriden çalınır.
  - FAF (Frekansı Değiştirilmiş Geri Bildirim): ses perdesi `faf_oktav` kadar kaydırılır
    (-0.25 oktav = biraz daha kalın ses). Düşük gecikmeli "iki okuma kafalı gecikme hattı"
    yöntemi kullanılır: ses, farklı hızda ilerleyen iki okuma noktasından okunur ve Hann
    pencereleriyle yumuşakça birleştirilir. Ek gecikme ortalama PENCERE_MS / 2'dir.
  - Geri bildirim açılıp kapanırken (Mod B'de takılma anında) sert geçiş olmaması için
    `gecis_ms` sürede yumuşak geçiş (crossfade) yapılır.

Kullanım (Windows komut istemi, sanal ortam açıkken):
  0) Mikrofondan ses kaydı (dosya moduna girdi hazırlamak için):
       python aaf_motor.py kaydet --giris 16 --sure 15 --cikti kayit.wav
  1) Dosya üzerinde dinleme (kulaklık gerekmez):
       python aaf_motor.py dosya --giris kayit.wav --cikti daf75.wav --daf 75
       python aaf_motor.py dosya --giris kayit.wav --cikti faf.wav --faf -0.25
  2) Canlı (mikrofon -> kulaklık):
       python aaf_motor.py canli --giris 16 --cikis 15 --daf 50 --faf -0.25
     Canlı modda komutlar (yazıp Enter):  a = geri bildirimi aç/kapat,
       d 75 = DAF 75 ms,  f -0.5 = FAF -0.5 oktav,  s = istatistik,  q = çıkış
"""
import argparse
import sys
import threading
import time

import numpy as np

PENCERE_MS = 30.0      # FAF okuma penceresi (ms). Ortalama ek gecikme bunun yarısı.
GECIS_MS = 40.0        # geri bildirim aç/kapa yumuşak geçiş süresi (öneri: 40 ms)
DAF_GECIS_MS = 30.0    # geri bildirim açıkken DAF süresi değişirse eski/yeni gecikme arası çapraz geçiş


class AAFMotor:
    """Örnek hızından bağımsız, blok tabanlı DAF/FAF işlemcisi. Thread güvenli parametre değişimi."""

    def __init__(self, sr=48000, maks_gecikme_ms=400.0):
        self.sr = sr
        self.N = int(sr * maks_gecikme_ms / 1000) + 4096           # döngüsel tampon boyu
        self.tampon = np.zeros(self.N, np.float32)
        self.yaz = 0                                                # bir sonraki yazma konumu
        self.W = sr * PENCERE_MS / 1000                             # FAF penceresi (örnek)
        self.faz = 0.0                                              # FAF okuma fazı [0,1)
        # Hedef parametreler (dışarıdan değiştirilir) ve anlık değerler (yumuşatılır)
        self.hedef_daf = 0.0                                        # örnek cinsinden
        self.daf = 0.0
        self.daf_eski = 0.0
        self.xf = 1.0                                               # DAF çapraz geçiş ilerlemesi (1 = bitti)
        self.oran = 1.0                                             # perde oranı (2**oktav)
        self.hedef_karisim = 0.0                                    # 0 = doğal ses, 1 = geri bildirim
        self.karisim = 0.0
        self.kilit = threading.Lock()
        # İstatistik
        self.islem_ms = []

    # ---------------------------------------------------------------- parametreler
    def ayarla(self, daf_ms=None, faf_oktav=None, acik=None):
        with self.kilit:
            if daf_ms is not None:
                self.hedef_daf = max(0.0, daf_ms) * self.sr / 1000
            if faf_oktav is not None:
                self.oran = float(2.0 ** faf_oktav)
            if acik is not None:
                self.hedef_karisim = 1.0 if acik else 0.0

    @property
    def acik(self):
        return self.hedef_karisim > 0.5

    # ---------------------------------------------------------------- yardımcı
    def _oku(self, konum):
        """Döngüsel tampondan kesirli konumda doğrusal aradeğerlemeyle okuma (vektörel)."""
        i0 = np.floor(konum).astype(np.int64)
        f = (konum - i0).astype(np.float32)
        a = self.tampon[i0 % self.N]
        b = self.tampon[(i0 + 1) % self.N]
        return a + f * (b - a)

    # ---------------------------------------------------------------- ana işlem
    def isle(self, x):
        """x: (n,) float32 mono blok -> (n,) işlenmiş blok."""
        t0 = time.perf_counter()
        n = len(x)
        with self.kilit:
            hedef_daf, oran, hedef_k = self.hedef_daf, self.oran, self.hedef_karisim

        # 1) Bloğu döngüsel tampona yaz
        idx = (self.yaz + np.arange(n)) % self.N
        self.tampon[idx] = x
        mutlak = self.yaz + np.arange(n, dtype=np.float64)          # her örneğin "şimdi" konumu

        # 2) DAF gecikmesi değişirse okuma noktası KAYDIRILMAZ (kaydırmak "vınn" gibi perde kayması yapar);
        #    bunun yerine eski ve yeni gecikmeden okunan sesler arasında kısa bir çapraz geçiş yapılır.
        if hedef_daf != self.daf:
            if self.karisim == 0.0 and hedef_k == 0.0:
                self.daf = hedef_daf                                # geri bildirim kapalı: anında
            elif self.xf >= 1.0:
                self.daf_eski, self.daf, self.xf = self.daf, hedef_daf, 0.0

        # 3) Islak (geri bildirimli) sinyal
        if abs(oran - 1.0) < 1e-4:
            oku = lambda d: self._oku(mutlak - d)
        else:
            # İki okuma kafası: gecikme = DAF + faz * W, faz (1-oran)/W hızıyla ilerler
            artim = (1.0 - oran) / self.W
            faz = (self.faz + artim * np.arange(1, n + 1)) % 1.0
            self.faz = float(faz[-1])
            faz2 = (faz + 0.5) % 1.0
            # Eşit güçlü geçiş: g1² + g2² = 1 (konuşma gibi geniş bantlı seste seviye sabit kalır)
            g1 = np.sin(np.pi * faz)
            g2 = np.sin(np.pi * faz2)
            oku = lambda d: (g1 * self._oku(mutlak - d - 2 - faz * self.W) +
                             g2 * self._oku(mutlak - d - 2 - faz2 * self.W)).astype(np.float32)
        islak = oku(self.daf)
        if self.xf < 1.0:
            w = np.clip(self.xf + np.arange(1, n + 1) / (self.sr * DAF_GECIS_MS / 1000), 0.0, 1.0)
            self.xf = float(w[-1])
            islak = (np.cos(0.5 * np.pi * w) * oku(self.daf_eski) + np.sin(0.5 * np.pi * w) * islak).astype(np.float32)

        # 4) Doğal ses ile geri bildirim arasında yumuşak geçiş
        k_adim = 1000.0 / (GECIS_MS * self.sr)
        k = np.clip(self.karisim + np.sign(hedef_k - self.karisim) * k_adim * np.arange(1, n + 1),
                    min(self.karisim, hedef_k), max(self.karisim, hedef_k))
        self.karisim = float(k[-1])
        y = ((1.0 - k) * x + k * islak).astype(np.float32)

        self.yaz = (self.yaz + n) % self.N
        self.islem_ms.append((time.perf_counter() - t0) * 1000)
        if len(self.islem_ms) > 20000:
            self.islem_ms = self.islem_ms[-10000:]
        return y

    def istatistik(self):
        a = np.array(self.islem_ms) if self.islem_ms else np.zeros(1)
        return {'blok_sayisi': len(self.islem_ms), 'ort_ms': float(a.mean()),
                'p99_ms': float(np.percentile(a, 99)), 'maks_ms': float(a.max())}


# ==================================================================== dosya modu
def wav_oku(yol):
    import wave
    with wave.open(yol, 'rb') as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError('Yalnızca 16-bit WAV desteklenir.')
    x = np.frombuffer(raw, '<i2').astype(np.float32) / 32768.0
    return x.reshape(-1, ch).mean(1), sr


def wav_yaz(yol, x, sr):
    import wave
    with wave.open(yol, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype('<i2').tobytes())


def dosya_modu(args):
    x, sr = wav_oku(args.giris)
    m = AAFMotor(sr)
    m.ayarla(daf_ms=args.daf, faf_oktav=args.faf, acik=True)
    m.karisim = 1.0                               # dosyada en baştan açık
    m.daf = m.hedef_daf                           # rampasız, doğrudan hedef gecikme
    y = np.concatenate([m.isle(x[i:i + args.blok]) for i in range(0, len(x), args.blok)])
    wav_yaz(args.cikti, y, sr)
    s = m.istatistik()
    print(f'Yazıldı: {args.cikti}  ({len(x) / sr:.1f} sn, {sr} Hz)  DAF={args.daf} ms  FAF={args.faf} oktav')
    print(f'Blok işlem süresi: ort {s["ort_ms"]:.3f} ms, %99 {s["p99_ms"]:.3f} ms, maks {s["maks_ms"]:.3f} ms '
          f'(blok süresi {args.blok / sr * 1000:.2f} ms)')


# ==================================================================== kayıt modu
def kaydet_modu(args):
    import sounddevice as sd
    print(f'{args.sure:.0f} saniye kayıt başlıyor; bir metni sesli okuyun...')
    x = sd.rec(int(args.sure * args.sr), samplerate=args.sr, channels=1, dtype='float32',
               device=int(args.giris) if args.giris is not None else None)
    sd.wait()
    x = x[:, 0]
    tepe = float(np.abs(x).max())
    # Seviye DEĞİŞTİRİLMEDEN kaydedilir: bu kayıt canlı sistemde seviye kalibrasyonu için de kullanılır
    wav_yaz(args.cikti, x, args.sr)
    print(f'Kaydedildi: {args.cikti}  (tepe seviyesi {tepe:.3f}'
          f'{"  -> çok düşük, mikrofonu yaklaştırın" if tepe < 0.02 else "  -> kırpılma olabilir, biraz uzaklaşın" if tepe > 0.98 else ""})')


# ==================================================================== canlı mod
def canli_modu(args):
    import sounddevice as sd
    m = AAFMotor(args.sr)
    m.ayarla(daf_ms=args.daf, faf_oktav=args.faf, acik=False)
    kesinti = {'n': 0}

    def callback(indata, outdata, frames, t, status):
        if status:
            kesinti['n'] += 1
        y = m.isle(indata[:, 0].astype(np.float32))
        outdata[:] = y[:, None]

    extra = sd.WasapiSettings(exclusive=True) if args.wasapi_ozel else None
    with sd.Stream(samplerate=args.sr, blocksize=args.blok, device=(args.giris, args.cikis),
                   channels=(1, args.cikis_kanal), dtype='float32', latency='low',
                   extra_settings=extra, callback=callback) as st:
        gi, co = st.latency
        print(f'Akış açık. Sürücü gecikmesi: giriş {gi * 1000:.1f} + çıkış {co * 1000:.1f} ms, '
              f'blok {args.blok} örnek ({args.blok / args.sr * 1000:.1f} ms).')
        print(f'Ayarlar: DAF {args.daf} ms, FAF {args.faf} oktav. Geri bildirim KAPALI (doğal ses).')
        print('Komutlar: a = aç/kapat | d 75 = DAF ms | f -0.5 = FAF oktav | s = istatistik | q = çıkış')
        while True:
            try:
                k = input('> ').strip().split()
            except EOFError:
                break
            if not k:
                continue
            if k[0] == 'q':
                break
            elif k[0] == 'a':
                m.ayarla(acik=not m.acik); print('Geri bildirim', 'AÇIK' if m.acik else 'KAPALI')
            elif k[0] == 'd' and len(k) > 1:
                m.ayarla(daf_ms=float(k[1])); print(f'DAF = {float(k[1])} ms')
            elif k[0] == 'f' and len(k) > 1:
                m.ayarla(faf_oktav=float(k[1])); print(f'FAF = {float(k[1])} oktav')
            elif k[0] == 's':
                s = m.istatistik()
                print(f'İşlem: ort {s["ort_ms"]:.3f} ms, %99 {s["p99_ms"]:.3f} ms, maks {s["maks_ms"]:.3f} ms | '
                      f'kesinti: {kesinti["n"]}')
            else:
                print('Bilinmeyen komut.')
    s = m.istatistik()
    print(f'Kapatıldı. İşlem süresi ort {s["ort_ms"]:.3f} ms, maks {s["maks_ms"]:.3f} ms; kesinti {kesinti["n"]}.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mod', choices=['kaydet', 'dosya', 'canli'])
    p.add_argument('--giris', help='dosya modunda WAV yolu; canlı modda mikrofon cihaz numarası')
    p.add_argument('--cikti', default='cikti.wav', help='dosya modunda çıktı WAV')
    p.add_argument('--cikis', type=int, default=None, help='canlı modda kulaklık cihaz numarası')
    p.add_argument('--cikis-kanal', type=int, default=1)
    p.add_argument('--sr', type=int, default=48000)
    p.add_argument('--blok', type=int, default=128)
    p.add_argument('--daf', type=float, default=0.0, help='DAF gecikmesi (ms)')
    p.add_argument('--faf', type=float, default=0.0, help='FAF perde kayması (oktav), ör. -0.25')
    p.add_argument('--wasapi-ozel', action='store_true')
    p.add_argument('--sure', type=float, default=15.0, help='kaydet modunda süre (sn)')
    args = p.parse_args()
    if args.mod == 'kaydet':
        kaydet_modu(args)
    elif args.mod == 'dosya':
        if not args.giris:
            sys.exit('--giris WAV dosyası gerekli')
        dosya_modu(args)
    else:
        args.giris = int(args.giris) if args.giris is not None else None
        canli_modu(args)


if __name__ == '__main__':
    main()
