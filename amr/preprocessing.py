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


def matched_filter(x: np.ndarray, scfg: SignalConfig, sps: int = None) -> np.ndarray:
    sps = sps or scfg.sps
    rrc = rrc_filter(scfg.rrc_beta, scfg.rrc_span, sps)
    return np.convolve(x, rrc, mode="same")


def _decimate_best(mf: np.ndarray, sps: int):
    """En yüksek enerjili zamanlama fazında sembol hızına indir.
    Döner: (semboller, zamanlama kontrastı = en iyi faz / ortalama faz enerjisi)."""
    energies = [np.mean(np.abs(mf[off::sps]) ** 2) for off in range(sps)]
    energies = np.asarray(energies)
    best_off = int(np.argmax(energies))
    contrast = float(energies[best_off] / (energies.mean() + 1e-12))
    return mf[best_off::sps], contrast


def estimate_sps(x: np.ndarray, scfg: SignalConfig) -> int:
    """Modülasyondan bağımsız sembol-hızı (sps) kestirimi.

    Her aday sps için eşleşmiş süzgeç + indirgeme yapıp zamanlama kontrastını
    (göz açıklığı) ölçer; doğru sps'te göz açık olduğundan kontrast en yüksektir.
    """
    best_sps, best_score = scfg.sps, -1.0
    for sps in scfg.sps_candidates:
        mf = matched_filter(x, scfg, sps=sps)
        _, contrast = _decimate_best(mf, sps)
        if contrast > best_score:
            best_score, best_sps = contrast, sps
    return best_sps


def symbol_rate_samples(x: np.ndarray, scfg: SignalConfig, sps: int = None) -> np.ndarray:
    """Eşleşmiş süzgeç + en yüksek enerjili zamanlama fazıyla sembol hızına indir."""
    sps = sps or scfg.sps
    mf = matched_filter(x, scfg, sps=sps)
    best, _ = _decimate_best(mf, sps)
    return normalize_power(best)


def preprocess(x2: np.ndarray, scfg: SignalConfig, sps: int = None):
    """Ham (2,N) çerçeveden hem oversampled hem sembol-hızı kompleks sinyali döndür.

    sps verilmezse: scfg.random_sps açıksa sps kestirilir, değilse scfg.sps kullanılır.
    Böylece sabit-sps (random_sps=False) hattı birebir korunur.
    """
    x = normalize_power(to_complex(x2))
    x = coarse_cfo_correct(x)
    x = normalize_power(x)
    if sps is None:
        sps = estimate_sps(x, scfg) if scfg.random_sps else scfg.sps
    sym = symbol_rate_samples(x, scfg, sps=sps)
    return x, sym
