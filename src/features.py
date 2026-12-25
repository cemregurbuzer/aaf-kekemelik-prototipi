"""
features.py — Akustik-prozodik öznitelik çıkarımı (TEK KAYNAK)

Bu dosya hem model eğitiminde (Colab, SEP-28k) hem de gerçek zamanlı sistemde
(Windows, canlı mikrofon) AYNEN kullanılacaktır. Eğitim ve canlı sistem farklı
öznitelik kodu kullanırsa model sahada sessizce bozulur; bu yüzden değişiklikler
yalnızca burada yapılmalıdır.

Akış:
  ses (16 kHz) -> ön işleme -> çerçeve öznitelikleri (25 ms / 10 ms)
              -> 500 ms bağlam segmentleri (250 ms kayma) -> istatistiksel özet vektörü
"""
import numpy as np
import librosa

# ---------------- Sabitler (önerideki değerler) ----------------
SR = 16000
WIN = 400            # 25 ms çerçeve
HOP = 160            # 10 ms kayma
N_FFT = 512
N_MFCC = 13
N_MELS = 40
PRE_EMPH = 0.97
F0_MIN, F0_MAX = 60.0, 400.0
F0_FRAME = 800       # F0 için 50 ms analiz penceresi (aynı çerçeve merkezli), düşük erkek seslerini yakalamak için
VOICED_RMS = 0.01    # bu RMS'in altındaki çerçeveler sessiz/ötümsüz sayılır (normalize sinyalde)
VOICED_CORR = 0.6    # periyodiklik eşiği: bunun altı ötümsüz (gürültü, sessizlik, sürtünmeli ünsüz)
TARGET_RMS = 0.05    # ön işlemede hedeflenen ortalama RMS seviyesi (~ -26 dBFS)

SEG_FRAMES = 50      # 500 ms
SEG_HOP = 25         # 250 ms (eğitimde). Canlı sistemde her 10 ms'de bir hesaplanacak.

FRAME_FEATURE_NAMES = ([f'mfcc{i}' for i in range(N_MFCC)] +
                       [f'dmfcc{i}' for i in range(N_MFCC)] +
                       ['f0_st', 'voiced', 'log_rms'])
STATS = ['mean', 'std', 'min', 'max', 'slope']
FEATURE_NAMES = [f'{f}_{s}' for f in FRAME_FEATURE_NAMES for s in STATS]


# ---------------- 1) Ön işleme ----------------
def preprocess(y, gain=None):
    """int16 veya float ses -> float32, ortalama çıkarılmış, seviye normalize edilmiş.

    gain=None ise sinyalin kendi RMS'ine göre normalize edilir (eğitim/klip modu).
    Canlı sistemde gain, kalibrasyon kaydından bir kez hesaplanıp sabit verilir.
    """
    y = np.asarray(y)
    if y.dtype == np.int16:
        y = y.astype(np.float32) / 32768.0
    y = y.astype(np.float32) - np.mean(y)            # mean removal (DC giderme)
    if gain is None:
        rms = np.sqrt(np.mean(y ** 2))
        gain = TARGET_RMS / rms if rms > 1e-6 else 1.0
    return y * gain


def compute_gain(y):
    """Kalibrasyon kaydından sabit kazanç hesaplar (canlı sistem için)."""
    y = np.asarray(y, dtype=np.float32)
    if np.abs(y).max() > 1.5:
        y = y / 32768.0
    y = y - y.mean()
    rms = np.sqrt(np.mean(y ** 2))
    return TARGET_RMS / rms if rms > 1e-6 else 1.0


# ---------------- 2) Çerçeve öznitelikleri ----------------
def n_frames(n_samples):
    return 1 + (n_samples - WIN) // HOP if n_samples >= WIN else 0


def frame_features(y):
    """Ön işlenmiş ses -> (çerçeve_sayısı, 29) matris.

    Sütunlar: 13 MFCC, 13 delta-MFCC, F0 (yarım ton, 100 Hz referans), ötümlülük (0/1), log-RMS
    Çerçeve i, y[i*HOP : i*HOP+WIN] aralığını kapsar (center=False).
    """
    nf = n_frames(len(y))
    if nf == 0:
        return np.zeros((0, len(FRAME_FEATURE_NAMES)), np.float32)

    # MFCC: ön-vurgulama + Hamming pencere
    # librosa n_fft=512'lik çerçeve kullanır; 400'lük Hamming penceresi bunun ortasına yerleşir.
    # (512-400)/2 = 56 örnek dolgu ile çerçeve i yine y[i*HOP : i*HOP+WIN] merkezli olur.
    y_pe = np.append(y[0], y[1:] - PRE_EMPH * y[:-1])
    y_pe = np.pad(y_pe, ((N_FFT - WIN) // 2, (N_FFT - WIN) // 2))
    mel = librosa.feature.melspectrogram(y=y_pe, sr=SR, n_fft=N_FFT, win_length=WIN, hop_length=HOP,
                                         window='hamming', n_mels=N_MELS, center=False, power=2.0)
    # Sabit tabanlı log: librosa'nın varsayılan top_db kırpması kaydın en yüksek değerine göre
    # çalışır; bu, 3 sn'lik klip ile canlı 500 ms pencerede farklı sonuç verirdi.
    log_mel = 10.0 * np.log10(mel + 1e-10)
    mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=N_MFCC)
    mfcc = mfcc[:, :nf]
    dmfcc = librosa.feature.delta(mfcc, width=9, mode='nearest') if nf >= 3 else np.zeros_like(mfcc)

    # RMS enerji (ön-vurgulamasız sinyal)
    frames = librosa.util.frame(y, frame_length=WIN, hop_length=HOP)[:, :nf]
    rms = np.sqrt(np.mean(frames ** 2, axis=0))
    log_rms = np.log(rms + 1e-5)

    # F0 (YIN). 50 ms pencere, 25 ms çerçeveyle aynı merkezde olacak şekilde dolgu yapılır.
    pad = (F0_FRAME - WIN) // 2
    y_f0 = np.pad(y, (pad, pad))
    f0 = librosa.yin(y_f0, fmin=F0_MIN, fmax=F0_MAX, sr=SR, frame_length=F0_FRAME,
                     hop_length=HOP, center=False)[:nf]
    # Periyodiklik kontrolü: bulunan periyotta normalize öz-ilinti. Gürültüde YIN rastgele bir
    # F0 döndürür; öz-ilinti düşük kalır ve çerçeve ötümsüz sayılır.
    fr = librosa.util.frame(y_f0, frame_length=F0_FRAME, hop_length=HOP)[:, :nf]
    T = np.clip(np.round(SR / f0).astype(int), 1, F0_FRAME - WIN)
    a = fr[:WIN]
    b = np.take_along_axis(fr, np.arange(WIN)[:, None] + T[None, :], axis=0)
    periodicity = (a * b).sum(0) / (np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)) + 1e-9)
    voiced = ((rms > VOICED_RMS) & (periodicity > VOICED_CORR) &
              (f0 > F0_MIN * 1.05) & (f0 < F0_MAX * 0.95)).astype(np.float32)
    f0_st = np.where(voiced > 0, 12 * np.log2(f0 / 100.0), 0.0)

    F = np.vstack([mfcc, dmfcc, f0_st[None], voiced[None], log_rms[None]]).T
    return F.astype(np.float32)


# ---------------- 3) 500 ms segment istatistikleri ----------------
_F0_COL = FRAME_FEATURE_NAMES.index('f0_st')
_V_COL = FRAME_FEATURE_NAMES.index('voiced')


def _slope_weights(n):
    t = np.arange(n, dtype=np.float32)
    t = t - t.mean()
    return t / (t ** 2).sum()


def segment_vector(seg):
    """(n_çerçeve, 29) çerçeve bloğu -> 145 boyutlu özet vektörü [mean, std, min, max, slope] x 29."""
    seg = seg.copy()
    v = seg[:, _V_COL] > 0
    # Ötümsüz çerçevelerde F0 tanımsız: segmentin ötümlü ortalamasıyla doldur (yoksa 0)
    seg[~v, _F0_COL] = seg[v, _F0_COL].mean() if v.any() else 0.0
    stats = np.stack([seg.mean(0), seg.std(0), seg.min(0), seg.max(0),
                      _slope_weights(len(seg)) @ seg], axis=1)
    return stats.reshape(-1).astype(np.float32)   # özellik-major sıralama = FEATURE_NAMES


def segment_features(F, seg_frames=SEG_FRAMES, hop=SEG_HOP):
    """Çerçeve matrisi -> (segment_sayısı, 145). seg_frames: pencere uzunluğu (çerçeve), hop: kayma."""
    starts = range(0, F.shape[0] - seg_frames + 1, hop)
    if len(starts) == 0:
        return np.zeros((0, len(FEATURE_NAMES)), np.float32)
    return np.stack([segment_vector(F[s:s + seg_frames]) for s in starts])


# ---------------- 4) Süre / zamansal yapı öznitelikleri (v2) ----------------
# Klinik gerekçe: blok = uzun sessiz veya sesin çıkamadığı (aktif ama ötümsüz) aralık,
# uzatma = spektrumun ve perdenin uzun süre sabit kalması, ses tekrarı = enerji zarfında
# ve spektrumda kısa aralıklı yinelenme. İstatistiksel özetler bu sürelerin uzunluğunu kaybeder.
SESSIZ_LOG_RMS = float(np.log(0.008))   # normalize sinyalde bunun altı sessiz kabul edilir
F0_SABIT_YT = 0.5                       # ardışık çerçeveler arası < 0.5 yarım ton = sabit perde
TEKRAR_GECIKME = (5, 25)                # 50–250 ms arası tekrarlar aranır

EK_FEATURE_NAMES = ['sessiz_oran', 'en_uzun_sessiz', 'sessiz_bolum_sayisi', 'en_uzun_otumlu',
                    'otumlu_gecis_sayisi', 'aktif_otumsuz_oran', 'en_uzun_aktif_otumsuz',
                    'aki_ort', 'aki_std', 'aki_maks', 'sabit_oran', 'en_uzun_sabit',
                    'en_uzun_f0_sabit', 'zarf_tekrar', 'spektral_tekrar']
_MFCC_SL = slice(1, N_MFCC)             # c0 (enerji) hariç spektral şekil
_RMS_COL = FRAME_FEATURE_NAMES.index('log_rms')


def _en_uzun_ve_sayi(mask):
    """Boolean dizideki en uzun ardışık True bloğunun uzunluğu ve blok sayısı."""
    if not mask.any():
        return 0, 0
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    uz = np.where(d == -1)[0] - np.where(d == 1)[0]
    return int(uz.max()), len(uz)


def spektral_aki(F):
    """Ardışık çerçeveler arası spektral değişim (c1..c12 Öklid uzaklığı), uzunluk len(F)-1.
    3 çerçevelik hareketli ortalamayla yumuşatılır: uzatma boyunca küçük dalgalanmalar
    'sabit' aralığı bölmesin."""
    a = np.linalg.norm(np.diff(F[:, _MFCC_SL], axis=0), axis=1)
    if len(a) >= 3:
        a = np.convolve(np.pad(a, 1, mode='edge'), np.ones(3) / 3, mode='valid')
    return a


def aki_esigi_hesapla(cerceve_listesi, q=0.25):
    """Eğitim verisinden 'sabit spektrum' eşiği: aktif çerçevelerdeki akının q. yüzdeliği.
    Bir kez hesaplanır, modelle birlikte saklanır ve canlı sistemde aynı değer kullanılır."""
    akilar = []
    for Fr in cerceve_listesi:
        aktif = Fr[:, _RMS_COL] >= SESSIZ_LOG_RMS
        a = spektral_aki(Fr)
        akilar.append(a[aktif[1:] & aktif[:-1]])
    return float(np.quantile(np.concatenate(akilar), q))


def ek_vector(seg, aki_esik):
    """(n, 29) çerçeve bloğu -> 15 süre/zamansal yapı özniteliği. Süreler pencere oranı (0–1) olarak."""
    n = len(seg)
    log_rms, voiced, f0 = seg[:, _RMS_COL], seg[:, _V_COL] > 0, seg[:, _F0_COL]
    sessiz = log_rms < SESSIZ_LOG_RMS
    aktif = ~sessiz
    aktif_otumsuz = aktif & ~voiced

    s_uz, s_say = _en_uzun_ve_sayi(sessiz)
    v_uz, _ = _en_uzun_ve_sayi(voiced)
    ao_uz, _ = _en_uzun_ve_sayi(aktif_otumsuz)

    aki = spektral_aki(seg)
    cift_aktif = aktif[1:] & aktif[:-1]
    a_akt = aki[cift_aktif]
    sabit = (aki < aki_esik) & cift_aktif
    sb_uz, _ = _en_uzun_ve_sayi(sabit)
    f0_sabit = (np.abs(np.diff(f0)) < F0_SABIT_YT) & voiced[1:] & voiced[:-1]
    f0_uz, _ = _en_uzun_ve_sayi(f0_sabit)

    # Enerji zarfının öz-ilintisi: kısa aralıklı tekrarlar (b-b-b) periyodik zarf üretir
    e = log_rms - log_rms.mean()
    ee = (e ** 2).sum()
    lo, hi = TEKRAR_GECIKME
    zarf = max(((e[:-k] * e[k:]).sum() / ee for k in range(lo, min(hi, n - 1) + 1)), default=0.0) if ee > 1e-6 else 0.0

    # Spektral öz-benzerlik: aralarında >= 80 ms olan iki aktif çerçevenin en yüksek kosinüs benzerliği
    M = seg[:, _MFCC_SL] - seg[aktif][:, _MFCC_SL].mean(0) if aktif.sum() > 1 else seg[:, _MFCC_SL] * 0
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    S = M @ M.T
    i, j = np.triu_indices(n, k=lo + 3)
    gecerli = aktif[i] & aktif[j]
    spek = float(S[i[gecerli], j[gecerli]].max()) if gecerli.any() else 0.0

    return np.array([sessiz.mean(), s_uz / n, s_say, v_uz / n,
                     np.sum(voiced[1:] != voiced[:-1]), aktif_otumsuz.mean(), ao_uz / n,
                     a_akt.mean() if len(a_akt) else 0.0, a_akt.std() if len(a_akt) else 0.0,
                     a_akt.max() if len(a_akt) else 0.0,
                     sabit.sum() / (n - 1), sb_uz / n, f0_uz / n, zarf, spek], dtype=np.float32)


def ek_features(F, aki_esik, seg_frames=SEG_FRAMES, hop=SEG_HOP):
    """Çerçeve matrisi -> (segment_sayısı, 15) süre öznitelikleri (segment_features ile aynı sıralama)."""
    starts = range(0, F.shape[0] - seg_frames + 1, hop)
    if len(starts) == 0:
        return np.zeros((0, len(EK_FEATURE_NAMES)), np.float32)
    return np.stack([ek_vector(F[s:s + seg_frames], aki_esik) for s in starts])


def clip_features(audio, aki_esik=None):
    """3 sn'lik SEP-28k klibi (int16) -> (10, 145) segment öznitelikleri.
    aki_esik verilirse v2: (10, 145 + 15) — istatistiksel özet + süre öznitelikleri."""
    Fr = frame_features(preprocess(audio))
    X = segment_features(Fr)
    if aki_esik is None:
        return X
    return np.hstack([X, ek_features(Fr, aki_esik)])
