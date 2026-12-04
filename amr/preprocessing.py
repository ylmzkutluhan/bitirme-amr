"""Öznitelik çıkarımı öncesi ön-işleme.

Sahada sınıf önceden bilinmediği için tüm adımlar modülasyondan bağımsız
(class-agnostic) seçildi:
  - güç normalizasyonu
  - kaba CFO düzeltme (spektral ağırlık merkezi) — PSK/QAM/FSK/FM/AM için ortak
  - eşleşmiş (RX) RRC süzgeci + en iyi sembol zamanlaması ile sembol hızına indirme
"""
from __future__ import annotations

import numpy as np

from .config import SignalConfig, rrc_filter


def to_complex(x2: np.ndarray) -> np.ndarray:
    """(2, N) reel diziyi kompleks I+jQ'ya çevir."""
    return x2[0].astype(np.float64) + 1j * x2[1].astype(np.float64)


def normalize_power(x: np.ndarray) -> np.ndarray:
    p = np.mean(np.abs(x) ** 2)
    return x / np.sqrt(p) if p > 0 else x


def coarse_cfo_correct(x: np.ndarray) -> np.ndarray:
    """Spektral ağırlık merkezini 0'a kaydırarak kaba frekans kaymasını giderir."""
    N = len(x)
    P = np.abs(np.fft.fft(x)) ** 2
    f = np.fft.fftfreq(N)
    denom = np.sum(P)
    if denom <= 0:
        return x
    centroid = np.sum(f * P) / denom
    n = np.arange(N)
    return x * np.exp(-1j * 2 * np.pi * centroid * n)


def matched_filter(x: np.ndarray, scfg: SignalConfig) -> np.ndarray:
    rrc = rrc_filter(scfg.rrc_beta, scfg.rrc_span, scfg.sps)
    return np.convolve(x, rrc, mode="same")


def symbol_rate_samples(x: np.ndarray, scfg: SignalConfig) -> np.ndarray:
    """Eşleşmiş süzgeç + en yüksek enerjili zamanlama fazıyla sembol hızına indir."""
    mf = matched_filter(x, scfg)
    best, best_e = mf[0::scfg.sps], -1.0
    for off in range(scfg.sps):
        s = mf[off::scfg.sps]
        e = np.mean(np.abs(s) ** 2)
        if e > best_e:
            best_e, best = e, s
    return normalize_power(best)


def preprocess(x2: np.ndarray, scfg: SignalConfig):
    """Ham (2,N) çerçeveden hem oversampled hem sembol-hızı kompleks sinyali döndür."""
    x = normalize_power(to_complex(x2))
    x = coarse_cfo_correct(x)
    x = normalize_power(x)
    sym = symbol_rate_samples(x, scfg)
    return x, sym
