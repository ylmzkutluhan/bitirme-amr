"""Dağıtıma hazır tahmin arayüzü.

Ham bir I/Q kaydını alır; eğitilmiş üç-modal modeli çalıştırır ve sahadaki
"parametre çıkarımı" görevine karşılık gelen bir sonuç sözlüğü döndürür:
  - modulation + confidence (güven)
  - analog/digital
  - carrier_offset (normalize, cycles/sample)
  - occupied_bw_99 (normalize bant genişliği, ITU-R SM.443 tarzı)
  - rel_power_db (giriş gücü, dBFS benzeri)
  - uncertain (güven eşiğin altındaysa True)

Sinyal işleme gerçek SDR örnekleme hızına göre ölçeklenir: normalize frekans
değerini gerçek Hz'e çevirmek için fs ile çarpın.
"""
from __future__ import annotations

from dataclasses import replace
import numpy as np
import torch

from .config import SignalConfig, NOISE_CLASS
from .preprocessing import preprocess, normalize_power, to_complex
from .features import extract_all
from .representations import constellation_image
from .models import TriModalNet


def spectral_flatness(x: np.ndarray) -> float:
    """Wiener entropisi: güç spektrumunun geometrik/aritmetik ortalama oranı.
    Düz spektrum (gürültü) -> yüksek; tepeli spektrum (sinyal) -> düşük.
    Not: beyaz Gauss gürültüsünün tek-pencere örnek düzlüğü ~0.56 (exp(-γ))
    civarındadır; sinyaller tipik olarak <0.4. Eşik bu ayrıma göre seçilir."""
    P = np.abs(np.fft.fft(x)) ** 2 + 1e-12
    gm = np.exp(np.mean(np.log(P)))
    am = np.mean(P)
    return float(gm / am)


def _carrier_and_bw(x: np.ndarray):
    """Spektrumdan taşıyıcı ofseti (ağırlık merkezi) ve %99 işgal bant genişliği."""
    N = len(x)
    P = np.abs(np.fft.fft(x)) ** 2
    f = np.fft.fftfreq(N)
    tot = np.sum(P) + 1e-12
    carrier = float(np.sum(f * P) / tot)
    # ITU-R SM.443: kenarlardan %0.5 / %99.5 kümülatif güç sınırları
    order = np.argsort(f)
    fs_sorted, Ps = f[order], P[order]
    cum = np.cumsum(Ps) / tot
    f_lo = fs_sorted[np.searchsorted(cum, 0.005)]
    f_hi = fs_sorted[min(np.searchsorted(cum, 0.995), N - 1)]
    return carrier, float(f_hi - f_lo)


class Predictor:
    def __init__(self, model_path: str, scaler_path: str,
                 scfg: SignalConfig = None, device: str = "cpu",
                 conf_threshold: float = 0.5, flatness_gate: float = 0.5):
        self.scfg = scfg or SignalConfig()
        self.device = device
        self.conf_threshold = conf_threshold
        self.flatness_gate = flatness_gate     # bunun üstü = boş kanal/gürültü
        ck = torch.load(model_path, map_location=device)
        self.mods = ck["mods"]
        # model değişken-sps verisiyle eğitildiyse tahminde de sps kestir
        if ck.get("random_sps") and not self.scfg.random_sps:
            self.scfg = replace(self.scfg, random_sps=True)
        self.has_noise_class = NOISE_CLASS in self.mods
        self.model = TriModalNet(feat_dim=ck["feat_dim"], n_mod=len(self.mods),
                                 image_backbone=ck.get("image_backbone", "small"))
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval().to(device)
        sc = np.load(scaler_path)
        self.mean, self.std = sc["mean"], sc["std"]

    def _frame(self, iq: np.ndarray) -> np.ndarray:
        """Girişi (2, frame_len) reel diziye getir (gerekirse ortadan pencerele)."""
        if np.iscomplexobj(iq):
            x2 = np.stack([iq.real, iq.imag]).astype(np.float32)
        else:
            x2 = np.asarray(iq, dtype=np.float32)
            if x2.ndim == 1:
                x2 = np.stack([x2, np.zeros_like(x2)])
        L = self.scfg.frame_len
        if x2.shape[1] >= L:
            s = (x2.shape[1] - L) // 2
            x2 = x2[:, s:s + L]
        else:
            x2 = np.pad(x2, ((0, 0), (0, L - x2.shape[1])))
        return x2

    @torch.no_grad()
    def predict(self, iq: np.ndarray) -> dict:
        x2 = self._frame(iq)
        raw_power_db = float(10 * np.log10(np.mean(x2 ** 2) + 1e-12))

        # I/Q dalı girişi (güç normalize)
        xn = x2 / (np.sqrt(np.mean(x2 ** 2)) + 1e-12)
        x_iq = torch.from_numpy(xn[None].astype(np.float32))

        # öznitelik + görüntü dalları
        x_osr, sym = preprocess(x2, self.scfg)
        feat = extract_all(x_osr, sym)
        feat = np.nan_to_num((feat - self.mean) / (self.std + 1e-12))
        x_feat = torch.from_numpy(feat[None].astype(np.float32))
        img = constellation_image(sym, bins=32)
        x_img = torch.from_numpy(img[None, None].astype(np.float32))

        logit_m, logit_a = self.model(x_iq, x_img, x_feat)
        pm = torch.softmax(logit_m, 1)[0].numpy()
        pa = torch.softmax(logit_a, 1)[0].numpy()
        mi = int(pm.argmax()); conf = float(pm[mi])

        xc = normalize_power(to_complex(x2))
        carrier, bw = _carrier_and_bw(xc)

        # --- boş kanal / gürültü kararı (üç bağımsız göstergenin birleşimi) ---
        flat = spectral_flatness(xc)
        p_noise = float(pm[self.mods.index(NOISE_CLASS)]) if self.has_noise_class else 0.0
        pred_is_noise = self.has_noise_class and self.mods[mi] == NOISE_CLASS
        dsp_gate = flat >= self.flatness_gate          # spektrum düz -> gürültü
        no_signal = bool(pred_is_noise or dsp_gate or conf < self.conf_threshold)

        return {
            "modulation": self.mods[mi],
            "confidence": conf,
            "no_signal": no_signal,            # boş kanal/gürültü/belirsiz
            "p_noise": p_noise,                # NN'in NOISE olasılığı
            "spectral_flatness": flat,         # 1'e yakın = gürültü benzeri
            "dsp_gate_noise": bool(dsp_gate),  # yalnız DSP kapısının kararı
            "analog": bool(pa.argmax() == 1),
            "p_analog": float(pa[1]),
            "carrier_offset": carrier,     # normalize (×fs → Hz)
            "occupied_bw_99": bw,          # normalize (×fs → Hz)
            "rel_power_db": raw_power_db,
            "uncertain": conf < self.conf_threshold,
            "top3": sorted(
                [(self.mods[i], float(pm[i])) for i in pm.argsort()[::-1][:3]],
                key=lambda t: -t[1]),
        }
