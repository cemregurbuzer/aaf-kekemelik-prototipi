"""
gecikme_testi.py — İP1: Düşük gecikmeli ses hattının yapılandırılması ve ölçülmesi (Windows)

Kullanım (komut isteminde, sanal ortam açıkken):
  python gecikme_testi.py cihazlar
      Ses cihazlarını ve sürücü türlerini (MME, DirectSound, WASAPI, WDM-KS) listeler.

  python gecikme_testi.py olc --giris 1 --cikis 3 --blok 128
      Kulaklıktan kısa "tık" sesleri çalar, mikrofonla geri kaydeder ve
      çıkış -> hava -> mikrofon -> giriş toplam gecikmesini (ms) ölçer.
      Mikrofonu kulaklığın hoparlörüne (kulak yastığına) yaklaştırın.

  python gecikme_testi.py dinle --giris 1 --cikis 3 --blok 128 --daf 0
      Mikrofonu canlı olarak kulaklığa aktarır (sesinizi duyarsınız).
      --daf 75 ile 75 ms gecikmeli geri bildirim (DAF) uygulanır. Çıkmak için Enter.

Ortak seçenekler:
  --sr 48000        Örnekleme hızı (Windows cihazlarının çoğu 48000 Hz kullanır)
  --blok 128        Blok (tampon) boyutu, örnek cinsinden. Küçük = düşük gecikme, ama kesinti riski.
  --wasapi-ozel     WASAPI özel (exclusive) mod: Windows ses karıştırıcısını atlar, gecikmeyi düşürür.
"""
import argparse
import sys
import time

import numpy as np
import sounddevice as sd


# ---------------------------------------------------------------- yardımcılar
def ayarlar(args):
    extra = None
    if args.wasapi_ozel:
        extra = sd.WasapiSettings(exclusive=True)
    return dict(samplerate=args.sr, blocksize=args.blok, device=(args.giris, args.cikis),
                channels=1, dtype='float32', latency='low', extra_settings=extra)


def cihazlar(_args):
    print(sd.query_devices())
    print('\nSürücü türleri (host API):')
    for i, h in enumerate(sd.query_hostapis()):
        print(f'  [{i}] {h["name"]:<22} cihazlar: {h["devices"]}')
    print('\n">" varsayılan giriş, "<" varsayılan çıkış. Testte kablolu mikrofon ve kulaklığınızın')
    print('WASAPI satırlarındaki numaralarını --giris ve --cikis olarak kullanın.')


# ---------------------------------------------------------------- 1) ölçüm
def chirp(sr, sure=0.05, f0=500.0, f1=4000.0):
    """50 ms'lik doğrusal frekans taraması (500 -> 4000 Hz). Kısa tıka göre gürültüye ve
    mikrofonun gürültü bastırma işlemine çok daha dayanıklıdır; eşleşen süzgeçle keskin tepe verir."""
    t = np.arange(int(sure * sr)) / sr
    k = (f1 - f0) / sure
    return (np.sin(2 * np.pi * (f0 * t + 0.5 * k * t * t)) * np.hanning(len(t))).astype(np.float32)


def test_sinyali(sr, adet=8, aralik_sn=1.0, bas_sn=0.8):
    ch = chirp(sr)
    n = int(sr * (bas_sn + adet * aralik_sn + 0.5))
    y = np.zeros(n, np.float32)
    konumlar = [int(sr * (bas_sn + k * aralik_sn)) for k in range(adet)]
    for p in konumlar:
        y[p:p + len(ch)] = 0.5 * ch
    return y, ch, konumlar


def esles(x, sablon):
    """FFT ile NORMALİZE çapraz ilinti (0–1). Yerel enerjiye bölündüğü için ortamdaki yüksek
    ama farklı sesler (konuşma, tıkırtı) yüksek skor alamaz; yalnızca chirp'in şekli eşleşir."""
    L = len(sablon)
    n = len(x) + L
    N = 1 << (n - 1).bit_length()
    c = np.fft.irfft(np.fft.rfft(x, N) * np.conj(np.fft.rfft(sablon, N)), N)[:len(x) - L + 1]
    e = np.concatenate([[0.0], np.cumsum(x * x)])
    yerel = np.sqrt(np.maximum(e[L:] - e[:-L], 0)) * np.linalg.norm(sablon) + 1e-12
    return np.abs(c) / yerel


def gecikme_bul(kayit, ch, konumlar, sr, ara_ms=400):
    """Her chirp için arama penceresindeki en güçlü eşleşme. SNR = tepe / ilk chirp'ten önceki sessiz
    bölgedeki en büyük eşleşme değeri (gürültü tabanı)."""
    c = esles(kayit.astype(np.float64), ch.astype(np.float64))
    gurultu = c[:max(konumlar[0] - int(0.05 * sr), 1)].max() + 1e-9
    W = int(sr * ara_ms / 1000)
    sonuc = []
    for p in konumlar:
        seg = c[p:p + W]
        if len(seg) == 0:
            continue
        k = int(np.argmax(seg))
        sonuc.append((k / sr * 1000, seg[k] / gurultu))
    return sonuc


def wav_yaz(yol, sr, sol, sag):
    import wave
    x = np.clip(np.stack([sol, sag], 1), -1, 1)
    with wave.open(yol, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((x * 32767).astype('<i2').tobytes())


def olc(args):
    y, ch, konumlar = test_sinyali(args.sr)
    kayit = np.zeros(len(y), np.float32)
    durum = {'i': 0, 'kesinti': 0}

    def callback(indata, outdata, frames, t, status):
        if status:
            durum['kesinti'] += 1
        i = durum['i']
        n = max(0, min(frames, len(y) - i))
        outdata[:] = 0
        outdata[:n, 0] = y[i:i + n]
        kayit[i:i + n] = indata[:n, 0]
        durum['i'] = i + frames
        if i + frames >= len(y):
            raise sd.CallbackStop

    print('Kulaklıktan 8 kısa "vıııt" sesi çalınacak (~9 sn).')
    print('Mikrofonu kulak yastığının içine doğru tutun, ortam sessiz olsun...')
    time.sleep(1.5)
    with sd.Stream(callback=callback, **ayarlar(args)) as st:
        gi, co = st.latency
        while st.active:
            sd.sleep(100)

    wav_yaz(args.wav, args.sr, y, kayit)
    sifir = float(np.mean(kayit == 0))
    s = gecikme_bul(kayit, ch, konumlar, args.sr)
    print(f'\nSürücünün bildirdiği gecikme: giriş {gi * 1000:.1f} + çıkış {co * 1000:.1f} = {(gi + co) * 1000:.1f} ms')
    print(f'Ses kesintisi (underrun/overrun): {durum["kesinti"]}   | kayıtta tam sıfır oranı: %{100 * sifir:.1f}')
    for i, (ms, snr) in enumerate(s):
        print(f'  ölçüm {i + 1}: {ms:6.1f} ms   (sinyal/gürültü {snr:6.1f}{"" if snr > 3 else "  -> zayıf, sayılmadı"})')
    gecerli = np.array([ms for ms, snr in s if snr > 3])
    print(f'Kayıt kaydedildi: {args.wav}  (sol kanal: çalınan, sağ kanal: kaydedilen)')

    if sifir > 0.05:
        print('\nUYARI: Kaydın önemli kısmı tamamen boş (sıfır). Mikrofon ses almıyor veya kesinti var.')
    if len(gecerli) < 4:
        print('\nSONUÇ: Güvenilir ölçüm yapılamadı (yeterli net eşleşme yok). Mikrofonu yaklaştırın/sesi artırın.')
        return
    # Gerçek gecikme sabittir: ölçümlerin çoğunluğunun birleştiği değeri al, aykırıları ayıkla
    merkez = np.median(gecerli)
    uyumlu = gecerli[np.abs(gecerli - merkez) <= 1.5]
    if len(uyumlu) < max(4, 0.6 * len(gecerli)):
        print(f'\nSONUÇ: GÜVENİLİR DEĞİL — ölçümler birbirini tutmuyor ({len(uyumlu)}/{len(gecerli)} uyumlu).')
        print('Gerçek gecikme sabit olmalıdır. Kayıt dosyasını (wav) inceleme için gönderin.')
        return
    aykiri = len(gecerli) - len(uyumlu)
    print(f'\nSONUÇ: Uçtan uca gecikme = {np.median(uyumlu):.1f} ms  '
          f'({len(uyumlu)} uyumlu ölçüm, yayılım {uyumlu.max() - uyumlu.min():.1f} ms'
          f'{f", {aykiri} aykırı ölçüm ayıklandı" if aykiri else ""})')
    print('Bu değer konuşmanızın kulaklığa ulaşma gecikmesidir (yazılım işlemi hariç). Hedef: <= 30 ms.')


# ---------------------------------------------------------------- 2) canlı aktarım (+ DAF)
def dinle(args):
    gecikme = int(args.sr * args.daf / 1000)
    tampon = np.zeros(gecikme + args.blok * 4 + 1, np.float32)   # döngüsel (ring) tampon
    durum = {'yaz': 0, 'kesinti': 0}

    def callback(indata, outdata, frames, t, status):
        if status:
            durum['kesinti'] += 1
        x = indata[:, 0]
        if gecikme == 0:
            outdata[:, 0] = x
            return
        N = len(tampon); w = durum['yaz']
        idx = (w + np.arange(frames)) % N
        tampon[idx] = x
        outdata[:, 0] = tampon[(idx - gecikme) % N]
        durum['yaz'] = (w + frames) % N

    kw = ayarlar(args)
    with sd.Stream(callback=callback, **kw) as st:
        gi, co = st.latency
        print(f'Sürücü bildirimi: giriş {gi * 1000:.1f} ms + çıkış {co * 1000:.1f} ms '
              f'= {(gi + co) * 1000:.1f} ms   (blok {args.blok} örnek = {args.blok / args.sr * 1000:.1f} ms)')
        if args.daf:
            print(f'DAF etkin: +{args.daf} ms ek gecikme.')
        print('Konuşun; sesinizi kulaklıkta duymalısınız. Çıkmak için Enter...')
        input()
    print(f'Kesinti (underrun/overrun) sayısı: {durum["kesinti"]}'
          f'{"  -> blok boyutunu artırın" if durum["kesinti"] > 5 else "  (iyi)"}')


# ---------------------------------------------------------------- ana
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('komut', choices=['cihazlar', 'olc', 'dinle'])
    p.add_argument('--giris', type=int, default=None, help='mikrofon cihaz numarası')
    p.add_argument('--cikis', type=int, default=None, help='kulaklık cihaz numarası')
    p.add_argument('--sr', type=int, default=48000)
    p.add_argument('--blok', type=int, default=128)
    p.add_argument('--daf', type=float, default=0.0, help='DAF gecikmesi (ms), yalnızca "dinle" için')
    p.add_argument('--wasapi-ozel', action='store_true')
    p.add_argument('--wav', default='olcum_kaydi.wav', help='ölçüm kaydının yazılacağı dosya')
    args = p.parse_args()
    try:
        {'cihazlar': cihazlar, 'olc': olc, 'dinle': dinle}[args.komut](args)
    except sd.PortAudioError as e:
        print('\nSes cihazı hatası:', e)
        print('İpucu: farklı --blok (256, 512), --sr 44100 deneyin veya --wasapi-ozel seçeneğini kaldırın/ekleyin.')
        sys.exit(1)


if __name__ == '__main__':
    main()
