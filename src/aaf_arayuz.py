"""
aaf_arayuz.py — İP5: Kullanıcı arayüzü
Kekemelik Akıcılık Destek Sistemi · Adaptif AAF Prototipi (TÜBİTAK 2209-A)

Çalıştırma (sanal ortam açıkken, aaf_proje klasöründe):
    pip install customtkinter          (bir kez)
    python aaf_arayuz.py

Özellikler
  - Kontrol / Mod A (sabit AAF) / Mod B (adaptif, olay tetiklemeli AAF)
  - Canlı mod: mikrofon -> DAF/FAF -> kulaklık
  - Dosya ile demo: bir WAV kaydı gerçek zamanlı çalınır, sistem canlıymış gibi işler (kulaklık gerekmez)
  - Anlık takılma olasılığı, kayan grafik, geri bildirim durumu, oturum istatistikleri, olay listesi
  - Kalibrasyon araçları: 40 sn kayıt alma, kişisel öğrenmeyi çalıştırma, kalibrasyon dosyası yükleme
  - Oturumu kaydetme (CSV + özet + ses dosyaları)
Kısayollar: 1 / 2 / 3 = mod, Boşluk = durdur
"""
import collections
import contextlib
import csv
import datetime
import io
import json
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog
from types import SimpleNamespace

import numpy as np
import customtkinter as ctk

import features as F
from aaf_motor import AAFMotor, wav_oku, wav_yaz
from aaf_canli import Model, Indirgeyici, Analizci, Kontrolcu

KLASOR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- tema
R = dict(arka='#F3F6FA', kart='#FFFFFF', kart2='#EEF2F7', cizgi='#DDE4EE', yazi='#1E293B', soluk='#64748B',
         vurgu='#0D9488', vurgu_k='#CCF1EC', vurgu_y='#0F766E', kirmizi='#E11D48', kirmizi_k='#FDE7EC',
         amber='#B45309', amber_k='#FEF3C7', yesil='#15803D', yesil_k='#DCFCE7', mavi='#0369A1', mavi_k='#E0F2FE',
         gri='#94A3B8', gri_k='#F1F5F9')
FONT = 'Segoe UI' if sys.platform.startswith('win') else 'DejaVu Sans'


def f(boy, kalin=False):
    return ctk.CTkFont(family=FONT, size=boy, weight='bold' if kalin else 'normal')


MOD_ADLARI = {'kontrol': 'Kontrol', 'a': 'Mod A · Sabit AAF', 'b': 'Mod B · Adaptif AAF'}
MOD_ACIKLAMA = {
    'kontrol': 'Geri bildirim kapalı. Sistem konuşmayı yalnızca izler ve takılma olasılığını gösterir.',
    'a': 'Klasik yaklaşım: DAF ve FAF konuşma boyunca sabit parametrelerle sürekli açıktır.',
    'b': 'Önerilen sistem: geri bildirim yalnızca takılma algılandığında devreye girer, akıcı konuşmada kapanır.'}


# ================================================================ ses cihazları
def sd_yukle():
    try:
        import sounddevice as sd
        return sd
    except Exception:
        return None


def cihazlari_listele(tum=False):
    """[(etiket, no, giris_kanal, cikis_kanal)] — varsayılan olarak yalnızca WASAPI (düşük gecikme)."""
    sd = sd_yukle()
    if sd is None:
        return [], []
    try:
        apis = sd.query_hostapis()
        girisler, cikislar = [], []
        for i, d in enumerate(sd.query_devices()):
            api = apis[d['hostapi']]['name']
            if not tum and 'WASAPI' not in api:
                continue
            kisa = api.replace('Windows ', '')
            etiket = f'{i} · {d["name"]}  [{kisa}]'
            if d['max_input_channels'] > 0:
                girisler.append((etiket, i, d['max_input_channels'], 0))
            if d['max_output_channels'] > 0:
                cikislar.append((etiket, i, 0, d['max_output_channels']))
        return girisler, cikislar
    except Exception:
        return [], []


# ================================================================ oturum motoru (arayüzden bağımsız)
class Oturum:
    def __init__(self, model_yolu):
        self.model = Model(model_yolu)
        self.kal = None
        self.kazanc, self.esik, self.acma = None, 0.5, 30.0
        self.kapama = 50.0                                    # önerideki varsayılan: 50 ms
        self.temel, self.ust = (50.0, -0.25), (100.0, -0.5)
        self.mod = 'b'
        self.kilit = threading.Lock()
        self.calisiyor, self.kaynak, self.bitti = False, None, False
        self.efekt_duyur = True
        self._sifirla()

    # ---------------------------------------------------- yardımcılar
    def _sifirla(self):
        self.gecmis = collections.deque(maxlen=3000)          # (t_ms, p, acik)
        self.seviye = collections.deque(maxlen=3000)          # (t_ms, rms)
        self.log = []
        self.olaylar = []                                     # (bas_ms, bit_ms)
        self.son = dict(p=None, acik=False, tetik=False, daf=self.temel[0], faf=self.temel[1], konusma=False, t=0.0)
        self.kesinti = 0
        self.atlanan = 0
        self.surucu_ms = None
        self.ornek = 0
        self.giris_kayit, self.cikis_kayit = [], []
        self.analiz = None
        self.motor = None

    def kalibrasyon_yukle(self, yol):
        d = json.load(open(yol, encoding='utf-8'))
        self.kal = d
        self.kazanc = float(d['kazanc'])
        self.esik = float(d['esik'])
        self.acma = float(d.get('acma_ms', 30))
        if d.get('kisisel'):
            self.model.kisisel_ayarla(d['kisisel'])
        else:
            self.model.kisisel = None
        return d

    def ayarla(self, **k):
        with self.kilit:
            if 'esik' in k:
                self.esik = k['esik']
            if 'kapama' in k:
                self.kapama = k['kapama']
            if 'acma' in k:
                self.acma = k['acma']
            if 'daf' in k or 'faf' in k:
                self.temel = (k.get('daf', self.temel[0]), k.get('faf', self.temel[1]))
                self.ust = (max(self.temel[0], 100.0), min(self.temel[1] * 2, self.temel[1]))
            if 'mod' in k:
                self.mod = k['mod']
            if getattr(self, 'kontrol', None) is not None:
                self.kontrol.esik, self.kontrol.acma_ms = self.esik, self.acma
                self.kontrol.kapama_ms = self.kapama
                self.kontrol.temel, self.kontrol.ust = self.temel, self.ust
                if 'mod' in k or self.kontrol.mod == 'a' or not self.kontrol.tetik:
                    self.kontrol.mod_ayarla(self.mod)

    # ---------------------------------------------------- başlat / durdur
    def baslat(self, kaynak, giris=None, cikis=None, cikis_kanal=1, wav=None, blok=256, sr=48000):
        if self.calisiyor:
            return
        self._sifirla()
        self.kaynak, self.bitti = kaynak, False
        if kaynak == 'dosya':
            self.wav_x, sr = wav_oku(wav)
            if sr % F.SR:
                raise ValueError('Dosyanın örnekleme hızı 16 kHz\'in katı olmalı (ör. 48000 Hz).')
            self.wav_konum = 0
            kazanc = self.kazanc if self.kazanc else F.compute_gain(Indirgeyici(sr)(self.wav_x))
        else:
            kazanc = self.kazanc
        self.sr, self.blok = sr, blok
        self.motor = AAFMotor(sr)
        self.kontrol = Kontrolcu(self.motor, mod=self.mod, esik=self.esik, acma_ms=self.acma, kapama_ms=self.kapama,
                                 temel=self.temel, ust=self.ust)
        self.indir = Indirgeyici(sr)
        self.analiz = Analizci(self.model, kazanc)
        self.kuyruk = queue.Queue(maxsize=4000)
        self.calisiyor = True
        self.analiz_is = threading.Thread(target=self._analiz_dongusu, daemon=True)
        self.analiz_is.start()

        sd = sd_yukle()
        self.akis = None
        if kaynak == 'canli':
            if sd is None:
                raise RuntimeError('sounddevice kullanılamıyor.')
            self.akis = sd.Stream(samplerate=sr, blocksize=blok, device=(giris, cikis), channels=(1, cikis_kanal),
                                  dtype='float32', latency='low', callback=self._cb_canli)
        elif kaynak == 'dosya' and sd is not None and cikis is not None:
            self.akis = sd.OutputStream(samplerate=sr, blocksize=blok, device=cikis, channels=cikis_kanal,
                                        dtype='float32', latency='low', callback=self._cb_dosya,
                                        finished_callback=self._bitti)
        if self.akis is not None:
            self.akis.start()
            try:
                lat = self.akis.latency
                self.surucu_ms = 1000 * (sum(lat) if isinstance(lat, (tuple, list)) else lat)
            except Exception:
                pass
        else:                                                 # ses çıkışı yok: sessiz gerçek zamanlı demo
            self.sessiz_is = threading.Thread(target=self._sessiz_dongu, daemon=True)
            self.sessiz_is.start()

    def durdur(self):
        if not self.calisiyor:
            return
        self.calisiyor = False
        try:
            if self.akis is not None:
                self.akis.stop(); self.akis.close()
        except Exception:
            pass
        with self.kilit:
            if self.kontrol.tetik:
                self.kontrol.olaylar.append((self.kontrol.olay_bas, self.son['t']))
                self.kontrol.tetik = False

    def _bitti(self):
        self.bitti = True

    # ---------------------------------------------------- ses geri çağırmaları (ses iş parçacığı)
    def _isle(self, blok, outdata):
        y = self.motor.isle(blok)
        # Dosya demosunda istenirse kayıt olduğu gibi çalınır (tespit yine yapılır ve gösterilir)
        outdata[:] = (y if (self.kaynak != 'dosya' or self.efekt_duyur) else blok)[:, None]
        try:
            self.kuyruk.put_nowait(blok)
        except queue.Full:
            pass
        if len(self.giris_kayit) < 15 * 60 * self.sr // max(len(blok), 1):    # en fazla 15 dk sakla
            self.giris_kayit.append(blok); self.cikis_kayit.append(y)

    def _cb_canli(self, indata, outdata, frames, t, status):
        if status:
            self.kesinti += 1
        self._isle(indata[:, 0].copy(), outdata)

    def _cb_dosya(self, outdata, frames, t, status):
        import sounddevice as sd
        if status:
            self.kesinti += 1
        i = self.wav_konum
        blok = self.wav_x[i:i + frames].astype(np.float32)
        if len(blok) < frames:
            blok = np.pad(blok, (0, frames - len(blok)))
        self.wav_konum = i + frames
        self._isle(blok, outdata)
        if self.wav_konum >= len(self.wav_x):
            raise sd.CallbackStop

    def _sessiz_dongu(self):
        """Ses aygıtı yokken dosyayı gerçek zamanlı hızda işler (yalnızca görsel demo)."""
        bas = time.perf_counter()
        n = 0
        cikis = np.zeros((self.blok, 1), np.float32)
        while self.calisiyor and self.kaynak == 'dosya':
            i = self.wav_konum
            if i >= len(self.wav_x):
                self.bitti = True
                break
            blok = self.wav_x[i:i + self.blok].astype(np.float32)
            if len(blok) < self.blok:
                blok = np.pad(blok, (0, self.blok - len(blok)))
            self.wav_konum = i + self.blok
            self._isle(blok, cikis)
            n += self.blok
            bekle = bas + n / self.sr - time.perf_counter()
            if bekle > 0:
                time.sleep(bekle)

    # ---------------------------------------------------- analiz (ayrı iş parçacığı)
    def _analiz_dongusu(self):
        bekleyen = 0
        while self.calisiyor or not self.kuyruk.empty():
            try:
                blok = self.kuyruk.get(timeout=0.1)
            except queue.Empty:
                if not self.calisiyor:
                    break
                continue
            self.ornek += len(blok)
            t_ms = self.ornek / self.sr * 1000
            self.seviye.append((t_ms, float(np.sqrt(np.mean(blok ** 2)))))
            x16 = self.indir(blok)
            self.analiz.ekle(x16)
            bekleyen += len(x16)
            if bekleyen < F.HOP:
                continue
            adim = bekleyen // F.HOP
            bekleyen -= adim * F.HOP
            if self.kuyruk.qsize() > 16:                      # geride kaldıysa en güncele atla
                self.atlanan += 1
                continue
            p = self.analiz.skor()
            with self.kilit:
                self.kontrol.guncelle(p, t_ms, 10.0 * adim, self.analiz.son_konusma)
                acik = self.motor.acik
                daf = self.motor.hedef_daf / self.sr * 1000
                faf = float(np.log2(self.motor.oran))
                self.son = dict(p=p, acik=acik, tetik=self.kontrol.tetik, daf=daf, faf=faf,
                                konusma=self.analiz.son_konusma, t=t_ms)
                if p is not None:
                    self.gecmis.append((t_ms, p, acik))
                    self.log.append((round(t_ms, 1), round(p, 4), int(acik), round(daf, 1), round(faf, 3)))

    # ---------------------------------------------------- arayüz için özet
    def anlik(self):
        with self.kilit:
            son = dict(self.son)
            olaylar = list(self.kontrol.olaylar) if getattr(self, 'kontrol', None) else []
            tetik = son['tetik']
        sure = son['t']
        acik_oran = 100 * np.mean([r[2] for r in self.log[-30000:]]) if self.log else 0.0
        # ilk 20 hesaplama kütüphane ısınmasını içerir (yalnızca açılışta); istatistiğe katılmaz
        sk = np.array(self.analiz.sure_ms[20:][-3000:]) if self.analiz and len(self.analiz.sure_ms) > 20 else np.zeros(1)
        ms = self.motor.istatistik() if self.motor else {'ort_ms': 0, 'maks_ms': 0}
        tum = olaylar + ([(self._olay_bas(), sure)] if tetik else [])
        return dict(son=son, sure=sure, olaylar=tum, acik_oran=acik_oran,
                    skor_ort=float(sk.mean()), skor_maks=float(sk.max()), motor_ort=ms['ort_ms'],
                    motor_maks=ms['maks_ms'], kesinti=self.kesinti, atlanan=self.atlanan, surucu=self.surucu_ms,
                    ilerleme=(self.wav_konum / len(self.wav_x)) if self.kaynak == 'dosya' else None)

    def _olay_bas(self):
        return self.kontrol.olay_bas if getattr(self, 'kontrol', None) else 0.0

    # ---------------------------------------------------- kaydet
    def kaydet(self, klasor):
        os.makedirs(klasor, exist_ok=True)
        with open(os.path.join(klasor, 'skor_log.csv'), 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            w.writerow(['zaman_ms', 'skor', 'geri_bildirim_acik', 'daf_ms', 'faf_oktav'])
            w.writerows(self.log)
        a = self.anlik()
        ozet = {'tarih': datetime.datetime.now().isoformat(timespec='seconds'), 'kaynak': self.kaynak,
                'mod': self.mod, 'esik': self.esik, 'acma_ms': self.acma, 'daf_temel': self.temel[0],
                'faf_temel': self.temel[1], 'sure_sn': round(a['sure'] / 1000, 1),
                'olay_sayisi': len(a['olaylar']), 'geri_bildirim_acik_yuzde': round(a['acik_oran'], 1),
                'skor_hesaplama_ort_ms': round(a['skor_ort'], 2), 'skor_hesaplama_maks_ms': round(a['skor_maks'], 2),
                'ses_motoru_ort_ms': round(a['motor_ort'], 3), 'kesinti': a['kesinti'],
                'surucu_gecikme_ms': a['surucu'], 'olaylar_sn': [[round(b / 1000, 2), round(e / 1000, 2)]
                                                                  for b, e in a['olaylar']],
                'kalibrasyon': {k: v for k, v in (self.kal or {}).items() if k != 'kisisel'}}
        with open(os.path.join(klasor, 'ozet.json'), 'w', encoding='utf-8') as fh:
            json.dump(ozet, fh, indent=1, ensure_ascii=False)
        if self.giris_kayit:
            wav_yaz(os.path.join(klasor, 'giris.wav'), np.concatenate(self.giris_kayit), self.sr)
            y = np.concatenate(self.cikis_kayit)
            tepe = float(np.abs(y).max()) or 1.0
            wav_yaz(os.path.join(klasor, 'cikis.wav'), y * (0.9 / tepe if tepe < 0.3 else 1.0), self.sr)
        return ozet


# ================================================================ arayüz bileşenleri
class Kart(ctk.CTkFrame):
    def __init__(self, ana, baslik=None, **k):
        super().__init__(ana, fg_color=R['kart'], corner_radius=14, border_width=1, border_color=R['cizgi'], **k)
        self.grid_columnconfigure(0, weight=1)
        self._satir = 0
        if baslik:
            ctk.CTkLabel(self, text=baslik.upper(), font=f(11, True), text_color=R['soluk'], anchor='w').grid(
                row=0, column=0, sticky='ew', padx=16, pady=(14, 6))
            self._satir = 1

    def ekle(self, w, pady=(0, 8), padx=16, **k):
        w.grid(row=self._satir, column=0, sticky='ew', padx=padx, pady=pady, **k)
        self._satir += 1
        return w


class Gosterge(ctk.CTkFrame):
    """Küçük istatistik kutusu: büyük değer + açıklama."""

    def __init__(self, ana, aciklama, renk=None):
        super().__init__(ana, fg_color=renk or R['kart2'], corner_radius=10)
        self.deger = ctk.CTkLabel(self, text='–', font=f(20, True), text_color=R['yazi'], anchor='w')
        self.deger.pack(fill='x', padx=12, pady=(10, 0))
        ctk.CTkLabel(self, text=aciklama, font=f(11), text_color=R['soluk'], anchor='w').pack(
            fill='x', padx=12, pady=(0, 10))

    def yaz(self, metin, renk=None):
        self.deger.configure(text=metin, text_color=renk or R['yazi'])


class AyarKaydirici(ctk.CTkFrame):
    def __init__(self, ana, baslik, bas, son, adim, deger, bicim, komut):
        super().__init__(ana, fg_color='transparent')
        self.bicim, self.komut = bicim, komut
        ust = ctk.CTkFrame(self, fg_color='transparent'); ust.pack(fill='x')
        ctk.CTkLabel(ust, text=baslik, font=f(12), text_color=R['yazi'], anchor='w').pack(side='left')
        self.etiket = ctk.CTkLabel(ust, text=bicim(deger), font=f(12, True), text_color=R['vurgu'])
        self.etiket.pack(side='right')
        self.kaydirici = ctk.CTkSlider(self, from_=bas, to=son, number_of_steps=int(round((son - bas) / adim)),
                                       command=self._degisti, button_color=R['vurgu'], progress_color='#7FD8CD',
                                       fg_color=R['cizgi'], button_hover_color=R['vurgu_y'], height=16)
        self.kaydirici.set(deger)
        self.kaydirici.pack(fill='x', pady=(4, 0))

    def _degisti(self, v):
        self.etiket.configure(text=self.bicim(v))
        self.komut(v)

    def ayarla(self, v):
        self.kaydirici.set(v)
        self.etiket.configure(text=self.bicim(v))


class CanliGrafik(tk.Canvas):
    """Son N saniyenin takılma olasılığı, eşik, geri bildirim aralıkları ve giriş seviyesi."""

    def __init__(self, ana, pencere_sn=10.0):
        super().__init__(ana, bg=R['kart'], highlightthickness=0, height=300)
        self.pencere = pencere_sn * 1000

    def ciz(self, gecmis, seviye, esik, simdi_ms):
        self.delete('all')
        W, H = max(self.winfo_width(), 200), max(self.winfo_height(), 160)
        sol, sag, ust, alt_serit = 44, 18, 22, 54
        gy0, gy1 = ust, H - alt_serit - 10                         # olasılık alanı
        sy0, sy1 = H - alt_serit + 6, H - 22                       # seviye şeridi
        t0 = simdi_ms - self.pencere
        X = lambda t: sol + (t - t0) / self.pencere * (W - sol - sag)
        Y = lambda p: gy1 - p * (gy1 - gy0)
        # ızgara
        for v in (0, 0.25, 0.5, 0.75, 1.0):
            self.create_line(sol, Y(v), W - sag, Y(v), fill=R['cizgi'])
            self.create_text(sol - 8, Y(v), text=f'{v:.2f}'.replace('.', ','), fill=R['soluk'],
                             font=(FONT, 9), anchor='e')
        for s in range(0, int(self.pencere / 1000) + 1, 2):
            x = X(simdi_ms - s * 1000)
            self.create_line(x, gy0, x, sy1, fill=R['cizgi'], dash=(2, 4))
            self.create_text(x, H - 8, text='şimdi' if s == 0 else f'−{s} sn', fill=R['soluk'], font=(FONT, 9),
                             anchor='e' if s == 0 else 'center')
        g = [r for r in gecmis if r[0] >= t0]
        # geri bildirim açık aralıkları
        bas = None
        son_t = g[-1][0] if g else simdi_ms
        for t, p, a in g + [(son_t, 0, False)]:
            if a and bas is None:
                bas = t
            elif not a and bas is not None:
                self.create_rectangle(X(bas), gy0, X(t), gy1, fill='#FDE2E8', outline='')
                self.create_rectangle(X(bas), gy0, X(t), gy0 + 4, fill=R['kirmizi'], outline='')
                bas = None
        # eşik
        self.create_line(sol, Y(esik), W - sag, Y(esik), fill='#D97706', dash=(6, 4), width=1.5)
        self.create_rectangle(sol + 4, Y(esik) - 18, sol + 70, Y(esik) - 3, fill=R['kart'], outline='')
        self.create_text(sol + 8, Y(esik) - 10, text=f'eşik {esik:.2f}'.replace('.', ','), fill=R['amber'],
                         font=(FONT, 9, 'bold'), anchor='w')
        # olasılık eğrisi
        if len(g) > 1:
            pts = []
            for t, p, a in g[::max(1, len(g) // 700)]:
                pts += [X(t), Y(p)]
            self.create_line(*pts, fill=R['vurgu'], width=2, smooth=False)
            t, p, a = g[-1]
            self.create_oval(X(t) - 4, Y(p) - 4, X(t) + 4, Y(p) + 4,
                             fill=R['kirmizi'] if a else R['vurgu'], outline='')
        # seviye şeridi
        self.create_text(sol - 8, (sy0 + sy1) / 2, text='ses', fill=R['soluk'], font=(FONT, 9), anchor='e')
        sv = [r for r in seviye if r[0] >= t0]
        if sv:
            m = max(1e-6, max(r[1] for r in sv))
            orta = (sy0 + sy1) / 2
            for t, r in sv[::max(1, len(sv) // 400)]:
                h = (r / m) * (sy1 - sy0) / 2
                self.create_line(X(t), orta - h, X(t), orta + h, fill='#A5B4C8')
        self.create_text(sol, gy0 - 2, text='Takılma olasılığı P(t)', fill=R['soluk'], font=(FONT, 9), anchor='sw')
        self.create_rectangle(W - sag - 128, gy0 - 11, W - sag - 118, gy0 - 3, fill=R['kirmizi'], outline='')
        self.create_text(W - sag - 113, gy0 - 7, text='geri bildirim açık', fill=R['soluk'], font=(FONT, 9), anchor='w')


class Isik(tk.Canvas):
    """Durum ışığı (takılmada atan kırmızı halka)."""

    def __init__(self, ana):
        super().__init__(ana, width=100, height=100, bg=R['kart'], highlightthickness=0)
        self.zemin = R['kart']
        self.faz = 0.0

    def ciz(self, renk, atis=False, zemin=None):
        if zemin and zemin != self.zemin:
            self.zemin = zemin
            self.configure(bg=zemin)
        self.delete('all')
        self.faz = (self.faz + 0.25) % (2 * np.pi)
        c = 50
        if atis:
            r2 = 38 + 8 * (0.5 + 0.5 * np.sin(self.faz))
            self.create_oval(c - r2, c - r2, c + r2, c + r2, outline=renk, width=3)
        self.create_oval(c - 32, c - 32, c + 32, c + 32, fill=renk, outline='')


# ================================================================ ana pencere
class Uygulama(ctk.CTk):
    def __init__(self, model_yolu, test=None):
        super().__init__()
        ctk.set_appearance_mode('light')
        self.title('Kekemelik Akıcılık Destek Sistemi — Adaptif AAF Prototipi')
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f'{min(1480, sw - 40)}x{min(900, sh - 90)}+10+10')
        self.minsize(1200, 740)
        self.configure(fg_color=R['arka'])
        self.oturum = Oturum(model_yolu)
        self.test = test
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self._ust_bar()
        self._sol_panel()
        self._orta_panel()
        self._sag_panel()
        self._cihazlari_yenile()
        kal = os.path.join(os.getcwd(), 'kalibrasyon.json')
        if os.path.exists(kal):
            self._kalibrasyon_yukle(kal)
        else:
            self._log('Kalibrasyon dosyası bulunamadı; genel model ve 0,50 eşikle çalışılacak.')
        self.bind('<Key-1>', lambda e: self._mod_sec(MOD_ADLARI['kontrol']))
        self.bind('<Key-2>', lambda e: self._mod_sec(MOD_ADLARI['a']))
        self.bind('<Key-3>', lambda e: self._mod_sec(MOD_ADLARI['b']))
        self.bind('<space>', lambda e: self._durdur())
        self.protocol('WM_DELETE_WINDOW', self._kapat)
        self._durum_guncelle()
        self.after(40, self._dongu)
        if test:
            self.after(600, lambda: self._dosya_demo(test))

    # ------------------------------------------------------------ üst bar
    def _ust_bar(self):
        bar = ctk.CTkFrame(self, fg_color=R['arka'], height=78)
        bar.grid(row=0, column=0, columnspan=3, sticky='ew', padx=20, pady=(16, 6))
        bar.grid_columnconfigure(1, weight=1)
        logo = tk.Canvas(bar, width=46, height=46, bg=R['arka'], highlightthickness=0)
        logo.grid(row=0, column=0, rowspan=2, padx=(0, 14))
        logo.create_oval(3, 3, 43, 43, fill=R['vurgu'], outline='')
        for i, h in enumerate((8, 16, 22, 14, 6)):                    # ses dalgası simgesi
            x = 13 + i * 5
            logo.create_line(x, 23 - h / 2, x, 23 + h / 2, fill='white', width=3, capstyle='round')
        ctk.CTkLabel(bar, text='Kekemelik Akıcılık Destek Sistemi', font=f(22, True),
                     text_color=R['yazi'], anchor='w').grid(row=0, column=1, sticky='w')
        ctk.CTkLabel(bar, text='Makine öğrenmesi tabanlı adaptif değiştirilmiş işitsel geri bildirim (AAF) prototipi'
                               '  ·  TÜBİTAK 2209-A', font=f(12), text_color=R['soluk'], anchor='w').grid(
            row=1, column=1, sticky='w')
        self.kal_rozet = ctk.CTkLabel(bar, text='', font=f(12, True), corner_radius=12, height=28)
        self.kal_rozet.grid(row=0, column=2, rowspan=2, padx=8)
        self.durum_rozet = ctk.CTkLabel(bar, text='', font=f(12, True), corner_radius=12, height=28)
        self.durum_rozet.grid(row=0, column=3, rowspan=2)

    # ------------------------------------------------------------ sol panel
    def _sol_panel(self):
        sol = ctk.CTkScrollableFrame(self, fg_color=R['arka'], width=310, scrollbar_button_color=R['kart2'])
        sol.grid(row=1, column=0, sticky='nsew', padx=(20, 10), pady=(6, 20))
        sol.grid_columnconfigure(0, weight=1)

        k = Kart(sol, 'Ses cihazları'); k.grid(row=0, column=0, sticky='ew', pady=(0, 12))
        ctk.CTkLabel(k, text='Mikrofon (giriş)', font=f(12), text_color=R['soluk'], anchor='w').grid(
            row=1, column=0, sticky='ew', padx=16)
        self.giris_cb = ctk.CTkComboBox(k, values=['—'], font=f(12), dropdown_font=f(12), state='readonly',
                                        fg_color=R['kart2'], border_color=R['cizgi'], button_color=R['cizgi'],
                                        button_hover_color=R['gri'], text_color=R['yazi'],
                                        dropdown_fg_color='#FFFFFF', dropdown_text_color=R['yazi'],
                                        dropdown_hover_color=R['mavi_k'])
        self.giris_cb.grid(row=2, column=0, sticky='ew', padx=16, pady=(2, 8))
        ctk.CTkLabel(k, text='Kulaklık / hoparlör (çıkış)', font=f(12), text_color=R['soluk'], anchor='w').grid(
            row=3, column=0, sticky='ew', padx=16)
        self.cikis_cb = ctk.CTkComboBox(k, values=['—'], font=f(12), dropdown_font=f(12), state='readonly',
                                        fg_color=R['kart2'], border_color=R['cizgi'], button_color=R['cizgi'],
                                        button_hover_color=R['gri'], text_color=R['yazi'],
                                        dropdown_fg_color='#FFFFFF', dropdown_text_color=R['yazi'],
                                        dropdown_hover_color=R['mavi_k'])
        self.cikis_cb.grid(row=4, column=0, sticky='ew', padx=16, pady=(2, 8))
        alt = ctk.CTkFrame(k, fg_color='transparent'); alt.grid(row=5, column=0, sticky='ew', padx=16, pady=(0, 14))
        self.tum_sur = ctk.CTkCheckBox(alt, text='Tüm sürücüler', font=f(12), command=self._cihazlari_yenile,
                                       text_color=R['yazi'], border_color=R['gri'],
                                       fg_color=R['vurgu'], hover_color=R['vurgu_k'], checkbox_width=18,
                                       checkbox_height=18)
        self.tum_sur.pack(side='left')
        self.blok_cb = ctk.CTkSegmentedButton(alt, values=['128', '256', '512'], font=f(11),
                                              selected_color='#99E2D8', selected_hover_color='#99E2D8',
                                              unselected_color=R['kart2'], unselected_hover_color=R['cizgi'],
                                              fg_color=R['kart2'], text_color=R['yazi'])
        self.blok_cb.set('256'); self.blok_cb.pack(side='right')
        ctk.CTkLabel(alt, text='blok', font=f(11), text_color=R['soluk']).pack(side='right', padx=6)

        k = Kart(sol, 'Kalibrasyon'); k.grid(row=1, column=0, sticky='ew', pady=(0, 12))
        self.kal_bilgi = ctk.CTkLabel(k, text='', font=f(12), text_color=R['yazi'], justify='left', anchor='w')
        k.ekle(self.kal_bilgi)
        self.kal_test = ctk.CTkLabel(k, text='', font=f(11), text_color=R['soluk'], justify='left', anchor='w')
        k.ekle(self.kal_test)
        k.ekle(ctk.CTkButton(k, text='Kalibrasyon dosyası yükle…', font=f(12), fg_color=R['kart2'], text_color=R['yazi'],
                             hover_color=R['cizgi'], command=self._kalibrasyon_sec), pady=(2, 14))

        k = Kart(sol, 'Geri bildirim ayarları'); k.grid(row=2, column=0, sticky='ew', pady=(0, 12))
        self.daf_k = k.ekle(AyarKaydirici(k, 'DAF gecikmesi', 25, 150, 5, 50,
                                          lambda v: f'{v:.0f} ms', lambda v: self.oturum.ayarla(daf=float(v))))
        self.faf_k = k.ekle(AyarKaydirici(k, 'FAF perde kayması', -1.0, 0.0, 0.05, -0.25,
                                          lambda v: f'{v:+.2f} oktav'.replace('.', ','),
                                          lambda v: self.oturum.ayarla(faf=float(v))))
        self.esik_k = k.ekle(AyarKaydirici(k, 'Tetikleme eşiği', 0.05, 0.95, 0.01, 0.5,
                                           lambda v: f'{v:.2f}'.replace('.', ','),
                                           lambda v: self.oturum.ayarla(esik=float(v))))
        self.acma_k = k.ekle(AyarKaydirici(k, 'Açılma süresi', 30, 300, 10, 30,
                                           lambda v: f'{v:.0f} ms', lambda v: self.oturum.ayarla(acma=float(v))),
                             pady=(0, 8))
        self.kapama_k = k.ekle(AyarKaydirici(k, 'Kapanma gecikmesi (koruma)', 50, 2000, 50, 50,
                                             lambda v: f'{v:.0f} ms' if v < 1000 else f'{v / 1000:.2f} sn'.replace('.', ','),
                                             lambda v: self.oturum.ayarla(kapama=float(v))), pady=(0, 6))
        k.ekle(ctk.CTkLabel(k, text='Kapanma gecikmesi: takılma bittikten sonra geri bildirim bu süre kadar açık '
                                 'kalır (sonraki kelimeleri korur). Uzun takılmalarda (>300 ms) DAF 100 ms, FAF iki '
                                 'katına kademeli çıkar.',
                            font=f(11), text_color=R['soluk'], wraplength=280, justify='left', anchor='w'),
               pady=(0, 8))
        k.ekle(ctk.CTkButton(k, text='Kalibrasyon değerlerine dön', font=f(12), fg_color=R['kart2'],
                             text_color=R['yazi'], hover_color=R['cizgi'], command=self._varsayilana_don),
               pady=(0, 14))

        k = Kart(sol, 'Kalibrasyon araçları'); k.grid(row=3, column=0, sticky='ew', pady=(0, 4))
        satir = ctk.CTkFrame(k, fg_color='transparent'); k.ekle(satir)
        self.kayit_ad = ctk.CTkEntry(satir, font=f(12), fg_color=R['kart2'], border_color=R['cizgi'], text_color=R['yazi'])
        self.kayit_ad.insert(0, self._yeni_kayit_adi())
        self.kayit_ad.pack(side='left', fill='x', expand=True)
        self.kayit_btn = ctk.CTkButton(satir, text='40 sn kaydet', width=110, font=f(12), fg_color=R['kart2'],
                                       text_color=R['yazi'], text_color_disabled=R['soluk'],
                                       hover_color=R['cizgi'], command=self._kayit_al)
        self.kayit_btn.pack(side='right', padx=(8, 0))
        self.kayit_bar = ctk.CTkProgressBar(k, progress_color=R['vurgu'], fg_color=R['kart2'], height=6)
        self.kayit_bar.set(0); k.ekle(self.kayit_bar)
        satir = ctk.CTkFrame(k, fg_color='transparent'); k.ekle(satir, pady=(0, 14))
        ctk.CTkButton(satir, text='etiketler.txt', width=110, font=f(12), fg_color=R['kart2'], text_color=R['yazi'],
                      hover_color=R['cizgi'], command=self._etiket_ac).pack(side='left')
        self.ogren_btn = ctk.CTkButton(satir, text='Kişisel öğrenmeyi çalıştır', font=f(12, True),
                                       fg_color=R['vurgu'], hover_color=R['vurgu_y'], text_color='#FFFFFF',
                                       text_color_disabled='#E6FFFB', command=self._kisisel_ogren)
        self.ogren_btn.pack(side='right', fill='x', expand=True, padx=(8, 0))

    # ------------------------------------------------------------ orta panel
    def _orta_panel(self):
        orta = ctk.CTkFrame(self, fg_color=R['arka'])
        orta.grid(row=1, column=1, sticky='nsew', padx=10, pady=(6, 20))
        orta.grid_columnconfigure(0, weight=1)
        orta.grid_rowconfigure(2, weight=1)

        k = Kart(orta); k.grid(row=0, column=0, sticky='ew', pady=(0, 12))
        self.mod_btn = ctk.CTkSegmentedButton(k, values=list(MOD_ADLARI.values()), font=f(13, True), height=40,
                                              selected_color='#99E2D8', selected_hover_color='#99E2D8',
                                              unselected_color=R['kart2'], unselected_hover_color=R['cizgi'],
                                              fg_color=R['kart2'], text_color=R['yazi'], command=self._mod_sec)
        self.mod_btn.set(MOD_ADLARI['b'])
        k.ekle(self.mod_btn, pady=(16, 6))
        self.mod_aciklama = ctk.CTkLabel(k, text=MOD_ACIKLAMA['b'], font=f(12), text_color=R['soluk'], anchor='w',
                                         justify='left', wraplength=560)
        k.ekle(self.mod_aciklama, pady=(0, 6))
        self.efekt_sw = ctk.CTkSwitch(k, text='Dosya demosunda geri bildirim sesini duyur', font=f(12),
                                      text_color=R['yazi'],
                                      progress_color=R['vurgu'], button_color='#FFFFFF', fg_color=R['cizgi'],
                                      command=lambda: setattr(self.oturum, 'efekt_duyur', bool(self.efekt_sw.get())))
        self.efekt_sw.select()
        k.ekle(self.efekt_sw, pady=(0, 14))

        k = Kart(orta); k.grid(row=1, column=0, sticky='ew', pady=(0, 12))
        self.durum_kart = k
        k.grid_columnconfigure(0, weight=0, minsize=124)          # durum ışığı sütunu asla küçülmesin
        k.grid_columnconfigure(1, weight=1)
        k.grid_columnconfigure(2, weight=0)
        self.isik = Isik(k); self.isik.grid(row=0, column=0, rowspan=3, padx=(14, 6), pady=12)
        self.durum_baslik = ctk.CTkLabel(k, text='Hazır', font=f(22, True), text_color=R['yazi'], anchor='w')
        self.durum_baslik.grid(row=0, column=1, sticky='sw', pady=(18, 0))
        self.durum_alt = ctk.CTkLabel(k, text='', font=f(13), text_color=R['soluk'], anchor='w')
        self.durum_alt.grid(row=1, column=1, sticky='nw')
        cip = ctk.CTkFrame(k, fg_color='transparent'); cip.grid(row=2, column=1, columnspan=2, sticky='nw', pady=(4, 14))
        self.cip_daf = ctk.CTkLabel(cip, text='DAF —', font=f(12, True), fg_color=R['kart2'], corner_radius=10,
                                    height=28, width=104)
        self.cip_daf.pack(side='left', padx=(0, 8))
        self.cip_faf = ctk.CTkLabel(cip, text='FAF —', font=f(12, True), fg_color=R['kart2'], corner_radius=10,
                                    height=28, width=124)
        self.cip_faf.pack(side='left', padx=(0, 8))
        self.cip_kon = ctk.CTkLabel(cip, text='konuşma —', font=f(12, True), fg_color=R['kart2'], corner_radius=10,
                                    height=28, width=116)
        self.cip_kon.pack(side='left')
        sag = ctk.CTkFrame(k, fg_color='transparent'); sag.grid(row=0, column=2, rowspan=2, padx=(6, 18), pady=(12, 0), sticky='ne')
        self.p_deger = ctk.CTkLabel(sag, text='–', font=f(38, True), text_color=R['yazi'])
        self.p_deger.pack(anchor='e')
        ctk.CTkLabel(sag, text='takılma olasılığı', font=f(12), text_color=R['soluk']).pack(anchor='e')
        self.p_bar = ctk.CTkProgressBar(sag, width=150, height=10, progress_color=R['vurgu'], fg_color=R['kart2'])
        self.p_bar.set(0); self.p_bar.pack(anchor='e', pady=(8, 0))

        k = Kart(orta, 'Canlı izleme · son 10 saniye'); k.grid(row=2, column=0, sticky='nsew', pady=(0, 12))
        k.grid_rowconfigure(1, weight=1)
        self.grafik = CanliGrafik(k)
        self.grafik.grid(row=1, column=0, sticky='nsew', padx=10, pady=(0, 10))
        self.ilerleme = ctk.CTkProgressBar(k, height=4, progress_color=R['mavi'], fg_color=R['kart'])
        self.ilerleme.set(0)
        self.ilerleme.grid(row=2, column=0, sticky='ew', padx=16, pady=(0, 12))

        bar = ctk.CTkFrame(orta, fg_color='transparent'); bar.grid(row=3, column=0, sticky='ew')
        self.canli_btn = ctk.CTkButton(bar, text='●  Canlı başlat', font=f(14, True), height=46, corner_radius=12,
                                       fg_color=R['vurgu'], hover_color=R['vurgu_y'], text_color='#FFFFFF',
                                       command=self._canli)
        self.canli_btn.pack(side='left', fill='x', expand=True, padx=(0, 8))
        self.demo_btn = ctk.CTkButton(bar, text='▶  Dosya ile demo', font=f(14, True), height=46, corner_radius=12,
                                      fg_color=R['mavi_k'], hover_color='#C7E6FB', text_color=R['mavi'],
                                      command=self._dosya_sec)
        self.demo_btn.pack(side='left', fill='x', expand=True, padx=(0, 8))
        self.dur_btn = ctk.CTkButton(bar, text='■  Durdur', font=f(14, True), height=46, corner_radius=12, width=130,
                                     fg_color=R['kirmizi_k'], hover_color='#FBCFD9', text_color=R['kirmizi'],
                                     command=self._durdur)
        self.dur_btn.pack(side='left', padx=(0, 8))
        self.kaydet_btn = ctk.CTkButton(bar, text='Kaydet', font=f(13, True), height=46, corner_radius=12,
                                        width=140, fg_color=R['amber_k'], hover_color='#FDE68A',
                                        text_color=R['amber'], command=self._kaydet)
        self.kaydet_btn.pack(side='left', ipadx=6)

    # ------------------------------------------------------------ sağ panel
    def _sag_panel(self):
        sag = ctk.CTkFrame(self, fg_color=R['arka'], width=310)
        sag.grid(row=1, column=2, sticky='nsew', padx=(10, 20), pady=(6, 20))
        sag.grid_columnconfigure(0, weight=1)
        sag.grid_rowconfigure(1, weight=1)
        sag.grid_rowconfigure(2, weight=1)

        k = Kart(sag, 'Oturum'); k.grid(row=0, column=0, sticky='ew', pady=(0, 12))
        izgara = ctk.CTkFrame(k, fg_color='transparent'); k.ekle(izgara, pady=(0, 14))
        izgara.grid_columnconfigure((0, 1), weight=1, uniform='g')
        adlar = [('sure', 'süre', R['mavi_k']), ('olay', 'takılma olayı', R['kirmizi_k']),
                 ('acik', 'geri bildirim açık', R['amber_k']), ('ortolay', 'ort. olay süresi', R['gri_k']),
                 ('skor', 'skor hesaplama (ort / maks)', R['yesil_k']), ('motor', 'ses motoru (blok başına)', R['yesil_k']),
                 ('surucu', 'sürücü gecikmesi', R['mavi_k']), ('kesinti', 'ses kesintisi', R['gri_k'])]
        self.g = {}
        for i, (ad, ac, renk) in enumerate(adlar):
            g = Gosterge(izgara, ac, renk)
            g.grid(row=i // 2, column=i % 2, sticky='ew', padx=4, pady=4)
            self.g[ad] = g

        k = Kart(sag, 'Algılanan takılmalar'); k.grid(row=1, column=0, sticky='nsew', pady=(0, 12))
        k.grid_rowconfigure(1, weight=1)
        self.olay_kutu = ctk.CTkTextbox(k, font=ctk.CTkFont(family='Consolas' if FONT == 'Segoe UI' else 'DejaVu Sans Mono',
                                                            size=12), fg_color=R['kart2'], text_color=R['yazi'],
                                        corner_radius=10, wrap='none')
        self.olay_kutu.grid(row=1, column=0, sticky='nsew', padx=16, pady=(0, 14))
        self.olay_kutu.configure(state='disabled')

        k = Kart(sag, 'Günlük'); k.grid(row=2, column=0, sticky='nsew')
        k.grid_rowconfigure(1, weight=1)
        self.log_kutu = ctk.CTkTextbox(k, font=f(11), fg_color=R['kart2'], text_color=R['soluk'], corner_radius=10,
                                       wrap='word')
        self.log_kutu.grid(row=1, column=0, sticky='nsew', padx=16, pady=(0, 14))
        self.log_kutu.configure(state='disabled')

    # ------------------------------------------------------------ yardımcılar
    def _log(self, metin):
        zaman = datetime.datetime.now().strftime('%H:%M:%S')
        self.log_kutu.configure(state='normal')
        ilk = self.log_kutu.get('1.0', 'end').strip() == ''
        self.log_kutu.insert('end', ('' if ilk else '\n') + f'{zaman}  {metin}')
        self.log_kutu.see('end')
        self.log_kutu.configure(state='disabled')

    def _yeni_kayit_adi(self):
        i = 1
        while os.path.exists(f'kayit_kal_{i}.wav'):
            i += 1
        return f'kayit_kal_{i}.wav'

    def _cihazlari_yenile(self):
        g, c = cihazlari_listele(bool(self.tum_sur.get()))
        self.giris_liste, self.cikis_liste = g, c
        if not g and not c:
            self.giris_cb.configure(values=['Ses cihazı bulunamadı']); self.giris_cb.set('Ses cihazı bulunamadı')
            self.cikis_cb.configure(values=['Ses cihazı bulunamadı']); self.cikis_cb.set('Ses cihazı bulunamadı')
            return
        self.giris_cb.configure(values=[e for e, *_ in g] or ['—'])
        self.cikis_cb.configure(values=[e for e, *_ in c] or ['—'])
        sd = sd_yukle()
        try:
            vg, vc = sd.default.device
        except Exception:
            vg = vc = None
        sec = lambda liste, v: next((e for e, n, *_ in liste if n == v), liste[0][0] if liste else '—')
        # Mikrofon: "Stereo Mix / karışım" gibi sanal girişleri değil, gerçek mikrofonu tercih et
        gercek = [e for e, *_ in g if any(k in e.lower() for k in ('mikrofon', 'microphone', 'mic'))
                  and not any(k in e.lower() for k in ('stereo', 'mix', 'karışım'))]
        varsayilan = sec(g, vg)
        if gercek and any(k in varsayilan.lower() for k in ('stereo', 'mix', 'karışım')) or (gercek and not varsayilan):
            varsayilan = next((e for e in gercek if 'usb' in e.lower()), gercek[0])
        self.giris_cb.set(varsayilan); self.cikis_cb.set(sec(c, vc))

    def _secili(self, cb, liste):
        etiket = cb.get()
        for e, n, gk, ck in liste:
            if e == etiket:
                return n, gk, ck
        return None, 0, 0

    def _kalibrasyon_sec(self):
        yol = filedialog.askopenfilename(title='Kalibrasyon dosyası', filetypes=[('Kalibrasyon', '*.json')])
        if yol:
            self._kalibrasyon_yukle(yol)

    def _kalibrasyon_yukle(self, yol):
        try:
            d = self.oturum.kalibrasyon_yukle(yol)
        except Exception as e:
            self._log(f'Kalibrasyon yüklenemedi: {e}')
            return
        self.esik_k.ayarla(self.oturum.esik)
        self.acma_k.ayarla(self.oturum.acma)
        kis = d.get('kisisel')
        model = (f'Karma model (genel %{100 * kis["agirlik"]:.0f} + kişisel)' if kis and kis['agirlik'] > 0
                 else 'Kişisel model' if kis else 'Genel model')
        self.kal_bilgi.configure(text=f'✓ {os.path.basename(yol)}\n{model}\nKişisel eşik {self.oturum.esik:.2f}  ·  '
                                      f'açılma {self.oturum.acma:.0f} ms'.replace('.', ','))
        bt = d.get('bagimsiz_test')
        if bt:
            ad = 'Genel model'
            sec = next((k for k in bt if k.startswith('Karma') and kis and f'%{100 * kis["agirlik"]:.0f}' in k), None) \
                or ('Kişisel model' if kis and kis['agirlik'] == 0 else ad)
            s, gnl = bt.get(sec, {}), bt.get(ad, {})
            self.kal_test.configure(text=(f'Bağımsız test (kayıt dışarıda bırakma):\n'
                                          f'yakalama %{100 * s.get("yakalama", 0):.0f}  ·  {s.get("yanlis_olay_dk", 0):.1f} yanlış/dk  ·  AUC {s.get("auc", 0):.3f}\n'
                                          f'genel model: %{100 * gnl.get("yakalama", 0):.0f}  ·  {gnl.get("yanlis_olay_dk", 0):.1f}/dk  ·  AUC {gnl.get("auc", 0):.3f}'
                                          ).replace('.', ','))
        else:
            self.kal_test.configure(text='')
        self._log(f'Kalibrasyon yüklendi: {os.path.basename(yol)} ({model}).')
        self._durum_guncelle()

    def _varsayilana_don(self):
        esik = float(self.oturum.kal['esik']) if self.oturum.kal else 0.5
        acma = float(self.oturum.kal.get('acma_ms', 30)) if self.oturum.kal else 30.0
        self.oturum.ayarla(esik=esik, acma=acma, daf=50.0, faf=-0.25, kapama=50.0)
        self.esik_k.ayarla(esik); self.acma_k.ayarla(acma); self.daf_k.ayarla(50); self.faf_k.ayarla(-0.25)
        self.kapama_k.ayarla(50)
        self._log(f'Ayarlar kalibrasyon değerlerine döndü (eşik {esik:.2f}, açılma {acma:.0f} ms, DAF 50 ms, '
                  f'FAF -0,25 okt).'.replace('0.', '0,'))

    def _mod_sec(self, ad):
        mod = {v: k for k, v in MOD_ADLARI.items()}[ad]
        self.mod_btn.set(ad)
        self.oturum.ayarla(mod=mod)
        self.mod_aciklama.configure(text=MOD_ACIKLAMA[mod])
        self._log(f'Mod: {ad}')

    def _durum_guncelle(self):
        if self.oturum.kal:
            self.kal_rozet.configure(text='  ✓ Kişisel kalibrasyon  ', fg_color=R['yesil_k'], text_color=R['yesil'])
        else:
            self.kal_rozet.configure(text='  Kalibrasyon yok  ', fg_color=R['gri_k'], text_color=R['soluk'])
        if self.oturum.calisiyor:
            ad = 'Canlı' if self.oturum.kaynak == 'canli' else 'Dosya demo'
            self.durum_rozet.configure(text=f'  ● {ad} çalışıyor  ', fg_color=R['kirmizi_k'], text_color=R['kirmizi'])
        else:
            self.durum_rozet.configure(text='  ● Hazır  ', fg_color=R['mavi_k'], text_color=R['mavi'])

    # ------------------------------------------------------------ eylemler
    def _baslat(self, kaynak, wav=None):
        if self.oturum.calisiyor:
            self._log('Önce çalışan oturumu durdurun.')
            return
        gi, _, _ = self._secili(self.giris_cb, self.giris_liste)
        ci, _, ck = self._secili(self.cikis_cb, self.cikis_liste)
        try:
            self.oturum.baslat(kaynak, giris=gi, cikis=ci, cikis_kanal=min(2, ck) if ck else 1, wav=wav,
                               blok=int(self.blok_cb.get()))
        except Exception as e:
            self._log(f'Başlatılamadı: {e}')
            return
        if kaynak == 'dosya' and self.oturum.akis is None:
            self._log('Ses çıkışı yok: dosya sessiz olarak gerçek zamanlı işleniyor.')
        self._log(('Canlı oturum başladı.' if kaynak == 'canli' else f'Dosya demosu: {os.path.basename(wav)}')
                  + f' Mod: {MOD_ADLARI[self.oturum.mod]}.')
        self._son_olay_sayisi = -1                   # listeyi yeni oturumda hemen yenile
        self.olay_kutu.configure(state='normal'); self.olay_kutu.delete('1.0', 'end')
        self.olay_kutu.insert('end', ' Henüz takılma algılanmadı.'); self.olay_kutu.configure(state='disabled')
        self._durum_guncelle()

    def _canli(self):
        self._baslat('canli')

    def _dosya_sec(self):
        yol = filedialog.askopenfilename(title='Demo için kayıt seçin', filetypes=[('WAV ses', '*.wav')])
        if yol:
            self._dosya_demo(yol)

    def _dosya_demo(self, yol):
        self._baslat('dosya', wav=yol)

    def _durdur(self):
        if not self.oturum.calisiyor:
            return
        self.oturum.durdur()
        a = self.oturum.anlik()
        self._log(f'Durduruldu. {a["sure"] / 1000:.1f} sn, {len(a["olaylar"])} olay, '
                  f'geri bildirim %{a["acik_oran"]:.0f} açık.'.replace('.', ','))
        self._durum_guncelle()

    def _kaydet(self):
        if not self.oturum.log:
            self._log('Kaydedilecek oturum yok.')
            return
        klasor = os.path.join('oturumlar', datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + f'_{self.oturum.mod}')
        try:
            self.oturum.kaydet(klasor)
            self._log(f'Oturum kaydedildi: {klasor}')
        except Exception as e:
            self._log(f'Kaydedilemedi: {e}')

    def _kayit_al(self):
        sd = sd_yukle()
        if sd is None:
            self._log('Kayıt için ses cihazı bulunamadı.')
            return
        gi, _, _ = self._secili(self.giris_cb, self.giris_liste)
        ad = self.kayit_ad.get().strip() or self._yeni_kayit_adi()
        sure, sr = 40, 48000
        self.kayit_btn.configure(state='disabled', text='Kaydediliyor…')
        self._log(f'{sure} sn kayıt başladı ({ad}). Bir metni sesli okuyun.')
        bas = time.time()

        def ilerle():
            if self.kayit_btn.cget('state') == 'disabled':
                self.kayit_bar.set(min(1.0, (time.time() - bas) / sure))
                self.after(100, ilerle)

        def is_():
            try:
                x = sd.rec(int(sure * sr), samplerate=sr, channels=1, dtype='float32', device=gi)
                sd.wait()
                wav_yaz(ad, x[:, 0], sr)
                tepe = float(np.abs(x).max())
                mesaj = (f'Kaydedildi: {ad} (tepe {tepe:.3f}). Takıldığınız saniyeleri etiketler.txt dosyasına '
                         f'"{ad}: 2-3, 5-6" biçiminde ekleyin.')
            except Exception as e:
                mesaj = f'Kayıt hatası: {e}'
            self.after(0, lambda: (self._log(mesaj), self.kayit_btn.configure(state='normal', text='40 sn kaydet'),
                                   self.kayit_bar.set(1.0), self.kayit_ad.delete(0, 'end'),
                                   self.kayit_ad.insert(0, self._yeni_kayit_adi())))
        ilerle()
        threading.Thread(target=is_, daemon=True).start()

    def _etiket_ac(self):
        yol = os.path.abspath('etiketler.txt')
        if not os.path.exists(yol):
            open(yol, 'w', encoding='utf-8').write('# Her satır:  kayit.wav: 2-3, 5-6\n')
        try:
            os.startfile(yol)                                                  # Windows
        except AttributeError:
            self._log(f'etiketler.txt: {yol}')

    def _kisisel_ogren(self):
        if not os.path.exists('etiketler.txt'):
            self._log('etiketler.txt bulunamadı.')
            return
        self.ogren_btn.configure(state='disabled', text='Öğreniyor… (1–2 dk)')
        self._log('Kişisel öğrenme başladı (kayıt dışarıda bırakma ile bağımsız test).')

        def is_():
            import aaf_canli
            args = SimpleNamespace(etiketler='etiketler.txt', model=os.path.join(KLASOR, 'model_lr_v2.json')
                                   if not os.path.exists('model_lr_v2.json') else 'model_lr_v2.json',
                                   blok=128, C=0.05, yanlis_hedef=10.0, acma_ms=100.0, kal_cikti='kalibrasyon.json')
            cikti = io.StringIO()
            try:
                with contextlib.redirect_stdout(cikti):
                    aaf_canli.kisisel_modu(args)
                ok = True
            except BaseException as e:
                cikti.write(f'\nHata: {e}')
                ok = False
            metin = cikti.getvalue()
            def bitir():
                for satir in metin.splitlines():
                    if any(s in satir for s in ('Yöntem', 'Genel model', 'Karma', 'Kişisel model', 'Seçilen', 'Hata')):
                        self._log(satir.strip())
                self.ogren_btn.configure(state='normal', text='Kişisel öğrenmeyi çalıştır')
                if ok:
                    self._kalibrasyon_yukle('kalibrasyon.json')
            self.after(0, bitir)
        threading.Thread(target=is_, daemon=True).start()

    def _kapat(self):
        self.oturum.durdur()
        self.destroy()

    # ------------------------------------------------------------ ana döngü (25 fps)
    def _dongu(self):
        try:
            self._ciz()
        finally:
            self.after(40, self._dongu)

    def _ciz(self):
        o = self.oturum
        if o.calisiyor and o.bitti:
            self._durdur()
            self._log('Dosya sona erdi.')
        calisiyor = o.calisiyor
        a = o.anlik() if o.motor else None
        son = a['son'] if a else dict(p=None, acik=False, tetik=False, konusma=False, daf=o.temel[0], faf=o.temel[1])
        mod = o.mod
        # durum kartı
        if not calisiyor:
            renk, bas, alt = R['gri'], 'Hazır', 'Canlı başlatın veya kayıtla demo yapın'
        elif mod == 'kontrol':
            renk, bas, alt = R['mavi'], 'Kontrol modu', 'Geri bildirim kapalı · yalnızca izleme'
        elif mod == 'a':
            renk, bas, alt = R['amber'], 'Sabit AAF açık', 'DAF ve FAF sürekli devrede'
        elif son['tetik']:
            renk, bas, alt = R['kirmizi'], 'TAKILMA ALGILANDI', 'Geri bildirim devrede'
        elif not son['konusma']:
            renk, bas, alt = R['gri'], 'Konuşma bekleniyor', 'Geri bildirim beklemede'
        else:
            renk, bas, alt = R['yesil'], 'Akıcı konuşma', 'Geri bildirim kapalı · doğal ses'
        zemin = {R['kirmizi']: R['kirmizi_k'], R['yesil']: R['yesil_k'], R['amber']: R['amber_k'],
                 R['mavi']: R['mavi_k']}.get(renk, R['kart'])
        if zemin != getattr(self, '_zemin', None):
            self._zemin = zemin
            self.durum_kart.configure(fg_color=zemin)
            for c in (self.cip_daf, self.cip_faf, self.cip_kon):
                c.configure(fg_color='#FFFFFF' if zemin != R['kart'] else R['kart2'])
        self.isik.ciz(renk, atis=calisiyor and mod == 'b' and son['tetik'], zemin=zemin)
        self.durum_baslik.configure(text=bas, text_color=renk if renk != R['gri'] else R['yazi'])
        self.durum_alt.configure(text=alt)
        acik = son['acik'] and calisiyor
        self.cip_daf.configure(text=f'DAF {son["daf"]:.0f} ms' if acik else 'DAF kapalı',
                               text_color=R['kirmizi'] if acik else R['soluk'])
        self.cip_faf.configure(text=(f'FAF {son["faf"]:+.2f} okt'.replace('.', ',')) if acik else 'FAF kapalı',
                               text_color=R['kirmizi'] if acik else R['soluk'])
        self.cip_kon.configure(text='konuşma var' if son['konusma'] and calisiyor else 'sessizlik',
                               text_color=R['yesil'] if son['konusma'] and calisiyor else R['soluk'])
        p = son['p']
        self.p_deger.configure(text='–' if p is None else f'{p:.2f}'.replace('.', ','),
                               text_color=R['kirmizi'] if (p is not None and p >= o.esik) else R['yazi'])
        self.p_bar.set(0 if p is None else p)
        self.p_bar.configure(progress_color=R['kirmizi'] if (p is not None and p >= o.esik) else R['vurgu'])
        # grafik
        if a:
            self.grafik.ciz(list(o.gecmis), list(o.seviye), o.esik, max(a['sure'], 1.0))
            self.ilerleme.set(a['ilerleme'] or 0)
            sureler = [e - b for b, e in a['olaylar']]
            dk, sn = divmod(a['sure'] / 1000, 60)
            self.g['sure'].yaz(f'{int(dk):02d}:{sn:04.1f}'.replace('.', ','))
            self.g['olay'].yaz(str(len(a['olaylar'])), R['kirmizi'] if a['olaylar'] else None)
            self.g['acik'].yaz(f'%{a["acik_oran"]:.0f}')
            self.g['ortolay'].yaz(f'{np.mean(sureler):.0f} ms' if sureler else '–')
            self.g['skor'].yaz(f'{a["skor_ort"]:.1f} / {a["skor_maks"]:.1f} ms'.replace('.', ','),
                               R['yesil'] if a['skor_maks'] < 10 else R['amber'])
            self.g['motor'].yaz(f'{a["motor_ort"]:.2f} ms'.replace('.', ','))
            self.g['surucu'].yaz(f'{a["surucu"]:.0f} ms' if a['surucu'] else '–')
            self.g['kesinti'].yaz(str(a['kesinti']), R['amber'] if a['kesinti'] else R['yesil'])
            durum_anahtari = (len(a['olaylar']), bool(son['tetik'] and calisiyor))
            if durum_anahtari != getattr(self, '_son_olay_sayisi', -1) or (a['olaylar'] and son['tetik']):
                self._son_olay_sayisi = durum_anahtari
                satirlar = []
                for i, (b, e) in enumerate(reversed(a['olaylar'])):
                    no = len(a['olaylar']) - i
                    dk, sn = divmod(b / 1000, 60)
                    devam = son['tetik'] and i == 0 and calisiyor
                    satirlar.append(f' #{no:<3} {int(dk):02d}:{sn:05.2f}   {(e - b) / 1000:4.2f} sn'
                                    + ('   ● sürüyor' if devam else ''))
                self.olay_kutu.configure(state='normal')
                self.olay_kutu.delete('1.0', 'end')
                self.olay_kutu.insert('end', '\n'.join(satirlar) if satirlar else ' Henüz takılma algılanmadı.')
                self.olay_kutu.configure(state='disabled')
        else:
            self.grafik.ciz([], [], o.esik, 10000.0)
        self._durum_guncelle()
        if self.test and getattr(self, '_test_t', None) is None:
            self._test_t = time.time()


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='model_lr_v2.json')
    p.add_argument('--test-demo', default=None, help='(geliştirme) açılışta bu dosyayla demo başlat')
    a = p.parse_args()
    if not os.path.exists(a.model):
        raise SystemExit(f'{a.model} bulunamadı. aaf_proje klasöründe çalıştırdığınızdan emin olun.')
    Uygulama(a.model, test=a.test_demo).mainloop()


if __name__ == '__main__':
    main()
