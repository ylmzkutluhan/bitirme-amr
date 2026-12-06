"""Kanal bozulmaları: faz kayması, taşıyıcı frekans kayması (CFO) ve AWGN.

Sinyal gücü üretim aşamasında 1'e normalize edildiğinden, hedef SNR için
gürültü varyansı doğrudan 10^(-SNR/10) olur (kompleks gürültü I ve Q'ya
eşit dağıtılır).
"""
from __future__ import annotations

import numpy as np

from .config import ChannelConfig


def apply_fading(x: np.ndarray, cfg: ChannelConfig,
                 rng: np.random.Generator) -> np.ndarray:
    """Çok-yollu (frekans-seçici) Rayleigh sönümleme: rastgele kompleks taplar."""
    if not cfg.apply_fading:
        return x
    L = int(rng.integers(1, cfg.fading_max_taps + 1))
    h = np.zeros(cfg.fading_max_delay + 1, dtype=complex)
    delays = rng.choice(np.arange(cfg.fading_max_delay + 1), size=L, replace=False)
    for d in delays:
        p = np.exp(-d / (cfg.fading_max_delay / 2.0 + 1e-9))   # üstel güç profili
        h[d] += np.sqrt(p / 2.0) * (rng.standard_normal() + 1j * rng.standard_normal())
    if not np.any(h):
        h[0] = 1.0
    y = np.convolve(x, h, mode="full")[: len(x)]
    return y


def apply_timing(x: np.ndarray, cfg: ChannelConfig,
                 rng: np.random.Generator) -> np.ndarray:
    """Kesirli örnek zamanlama ofseti (frekans bölgesinde faz rampası)."""
    if not cfg.apply_timing or cfg.timing_max <= 0:
        return x
    tau = rng.uniform(-cfg.timing_max, cfg.timing_max)
    f = np.fft.fftfreq(len(x))
    return np.fft.ifft(np.fft.fft(x) * np.exp(-1j * 2 * np.pi * f * tau))


def apply_iq_imbalance(x: np.ndarray, cfg: ChannelConfig,
                       rng: np.random.Generator) -> np.ndarray:
    """Alıcı IQ dengesizliği: I/Q kanalları arasında genlik ve faz uyumsuzluğu."""
    if not cfg.apply_iq_imbalance:
        return x
    a = rng.uniform(-cfg.iq_amp_max, cfg.iq_amp_max)
    p = np.deg2rad(rng.uniform(-cfg.iq_phase_max_deg, cfg.iq_phase_max_deg))
    I, Q = x.real, x.imag
    I2 = (1 + a) * I
    Q2 = (1 - a) * (Q * np.cos(p) + I * np.sin(p))
    return I2 + 1j * Q2


def apply_dc_offset(x: np.ndarray, cfg: ChannelConfig,
                    rng: np.random.Generator) -> np.ndarray:
    """Alıcı DC ofseti (LO sızıntısı): sabit kompleks bileşen ekler."""
    if not cfg.apply_dc or cfg.dc_max <= 0:
        return x
    dc = cfg.dc_max * (rng.uniform(-1, 1) + 1j * rng.uniform(-1, 1))
    return x + dc


def apply_phase_cfo(x: np.ndarray, cfg: ChannelConfig,
                    rng: np.random.Generator) -> np.ndarray:
    n = np.arange(len(x))
    out = x.copy()
    if cfg.phase_random:
        out = out * np.exp(1j * rng.uniform(0, 2 * np.pi))
    if cfg.apply_cfo and cfg.cfo_max > 0:
        foff = rng.uniform(-cfg.cfo_max, cfg.cfo_max)
        out = out * np.exp(1j * 2 * np.pi * foff * n)
    return out


def add_awgn(x: np.ndarray, snr_db: float,
             rng: np.random.Generator) -> np.ndarray:
    sig_power = np.mean(np.abs(x) ** 2)
    snr_lin = 10 ** (snr_db / 10.0)
    noise_power = sig_power / snr_lin
    noise = np.sqrt(noise_power / 2.0) * (
        rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x))
    )
    return x + noise


def apply_channel(clean: np.ndarray, snr_db: float, cfg: ChannelConfig,
                  rng: np.random.Generator) -> np.ndarray:
    y = apply_fading(clean, cfg, rng)          # çok-yollu sönümleme
    # güç normalizasyonu: SNR tanımı sönümleme sonrası sinyale göre tutulsun
    p = np.mean(np.abs(y) ** 2)
    if p > 0:
        y = y / np.sqrt(p)
    y = apply_timing(y, cfg, rng)              # kesirli zamanlama ofseti
    y = apply_phase_cfo(y, cfg, rng)           # faz + CFO (propagasyon + LO)
    # alıcı ön-uç (RX front-end) bozulmaları
    y = apply_iq_imbalance(y, cfg, rng)        # IQ dengesizliği
    p = np.mean(np.abs(y) ** 2)
    if p > 0:
        y = y / np.sqrt(p)                     # SNR tanımı için güç normalize
    y = apply_dc_offset(y, cfg, rng)           # DC ofset / LO sızıntısı
    if cfg.apply_awgn:
        y = add_awgn(y, snr_db, rng)
    return y.astype(np.complex64)
