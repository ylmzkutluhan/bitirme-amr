"""Model girişleri için sinyal temsilleri.

- constellation_image: ön-işlenmiş (eşleşmiş süzgeç + kaba CFO düzeltme) sembol-hızı
  noktalarının 2B yoğunluk histogramı. Yüksek SNR'da modülasyon mertebesini
  (QPSK/8PSK, 16QAM/64QAM) ayırt etmede en güçlü temsil.
"""
from __future__ import annotations

import numpy as np


def constellation_image(sym: np.ndarray, bins: int = 32, rng: float = 2.5) -> np.ndarray:
    """Birim güce normalize sembol-hızı kompleks sinyalden (bins x bins) görüntü."""
    s = sym / (np.sqrt(np.mean(np.abs(sym) ** 2)) + 1e-12)
    H, _, _ = np.histogram2d(
        s.real, s.imag, bins=bins, range=[[-rng, rng], [-rng, rng]]
    )
    H = np.log1p(H)                       # yoğunluk sıkıştırma
    m = H.max()
    if m > 0:
        H /= m
    return H.astype(np.float32)
