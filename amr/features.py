"""Geleneksel DSP öznitelikleri: yüksek dereceli kümülanlar + anlık istatistikler.

Kümülanlar, moment'lerden küme-bölüntüsü (set-partition) formülüyle hesaplanır;
böylece herhangi bir mertebe/eşlenik deseni için matematiksel olarak doğru
sonuç garanti edilir (elle türetilmiş hatalı formül riski yok).

cum(X1..Xn) = Σ_π (|π|-1)! (-1)^(|π|-1) Π_{B∈π} E[Π_{i∈B} Xi]
"""
from __future__ import annotations

from math import factorial
import numpy as np


# --- Küme bölüntüleri (set partitions) -------------------------------------
def _set_partitions(n: int):
    """0..n-1 kümesinin tüm bölüntülerini (blok listesi olarak) üretir."""
    if n == 0:
        yield []
        return
    first = n - 1
    for smaller in _set_partitions(n - 1):
        # yeni elemanı mevcut bloklardan birine ekle
        for i, block in enumerate(smaller):
            yield smaller[:i] + [block + [first]] + smaller[i + 1:]
        # ya da tek başına yeni blok yap
        yield smaller + [[first]]


# Performans için bölüntüleri bir kez önceden hesapla (n = 2,3,4,6)
_PART_CACHE = {n: list(_set_partitions(n)) for n in (2, 3, 4, 6)}


def _cumulant(samples: np.ndarray, conj_pattern) -> complex:
    """conj_pattern: her konum için True=eşlenik kullan. Kompleks kümülan döndürür."""
    n = len(conj_pattern)
    vals = [np.conj(samples) if c else samples for c in conj_pattern]
    total = 0.0 + 0.0j
    for part in _PART_CACHE[n]:
        k = len(part)
        coeff = factorial(k - 1) * ((-1) ** (k - 1))
        term = coeff
        for block in part:
            m = vals[block[0]].copy()
            for i in block[1:]:
                m = m * vals[i]
            term = term * np.mean(m)
        total += term
    return total


# İstenen kümülanlar: (p, q) -> p toplam mertebe, q eşlenik sayısı
_CUMS = {
    "C20": (2, 0), "C21": (2, 1),
    "C40": (4, 0), "C41": (4, 1), "C42": (4, 2),
    "C60": (6, 0), "C63": (6, 3),
}


def cumulant_features(sym: np.ndarray) -> dict:
    """Birim güce normalize sembol-hızı sinyalinden normalize kümülan büyüklükleri."""
    s = sym / np.sqrt(np.mean(np.abs(sym) ** 2) + 1e-12)
    c21 = np.mean(np.abs(s) ** 2).real  # ~1
    feats = {}
    for name, (p, q) in _CUMS.items():
        pattern = [False] * (p - q) + [True] * q
        c = _cumulant(s, pattern)
        norm = (c21 ** (p / 2)) + 1e-12       # ölçek değişmezliği
        feats[name] = np.abs(c) / norm        # faz değişmezliği için büyüklük
    return feats


# --- Anlık istatistikler (Azzouz-Nandi) ------------------------------------
def instantaneous_features(x: np.ndarray) -> dict:
    N = len(x)
    a = np.abs(x)
    a_n = a / (np.mean(a) + 1e-12)
    a_c = a_n - 1.0                       # merkezlenmiş normalize genlik

    # gamma_max: normalize-merkezli genliğin maks. spektral güç yoğunluğu
    A = np.abs(np.fft.fft(a_c)) ** 2
    gamma_max = np.max(A) / N

    phi = np.unwrap(np.angle(x))
    # artık doğrusal faz eğilimini (kalan CFO) çıkar
    t = np.arange(N)
    slope = np.polyfit(t, phi, 1)[0]
    phi_nl = phi - slope * t
    phi_nl -= np.mean(phi_nl)

    # güçlü genlikli örnekleri maskele (zayıf örneklerde faz gürültülü)
    thr = 1.0
    mask = a_n > thr
    if mask.sum() < 8:
        mask = np.ones(N, dtype=bool)

    sigma_dp = np.std(phi_nl[mask])            # doğrudan faz std
    sigma_ap = np.std(np.abs(phi_nl[mask]))    # mutlak faz std

    inst_freq = np.diff(phi) / (2 * np.pi)
    f_n = inst_freq - np.mean(inst_freq)
    sigma_af = np.std(np.abs(f_n))
    sigma_df = np.std(f_n)

    def kurtosis(v):
        v = v - np.mean(v)
        s2 = np.mean(v ** 2)
        return np.mean(v ** 4) / (s2 ** 2 + 1e-12)

    mu42_a = kurtosis(a_n)
    mu42_f = kurtosis(inst_freq)
    sigma_aa = np.std(np.abs(a_c))

    return {
        "gamma_max": gamma_max,
        "sigma_ap": sigma_ap,
        "sigma_dp": sigma_dp,
        "sigma_af": sigma_af,
        "sigma_df": sigma_df,
        "sigma_aa": sigma_aa,
        "mu42_a": mu42_a,
        "mu42_f": mu42_f,
    }


FEATURE_NAMES = list(_CUMS.keys()) + [
    "gamma_max", "sigma_ap", "sigma_dp", "sigma_af",
    "sigma_df", "sigma_aa", "mu42_a", "mu42_f",
]


def extract_all(x_osr: np.ndarray, sym: np.ndarray) -> np.ndarray:
    """Tüm öznitelikleri FEATURE_NAMES sırasına göre tek vektör olarak döndür."""
    f = {}
    f.update(cumulant_features(sym))
    f.update(instantaneous_features(x_osr))
    return np.array([f[k] for k in FEATURE_NAMES], dtype=np.float64)
