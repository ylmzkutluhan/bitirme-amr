"""Veri seti oluşturma: tüm (modülasyon, SNR) kombinasyonları için çerçeve
üretir, bölme (train/val/test) yapar ve metaveriyle birlikte diske kaydeder.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
import numpy as np

from .config import DatasetConfig, rrc_filter, ANALOG_FLAG, NOISE_CLASS
from .modulations import generate_clean_frame
from .channel import apply_channel


def _noise_frame(scfg, ccfg, rng):
    """Saf-gürültü (boş kanal / bilinmeyen dalga) çerçevesi: birim güce normalize
    kompleks Gauss + hafif renklendirme (AR(1)) + hafif DC sızıntısı."""
    n = scfg.frame_len
    w = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)
    a = rng.uniform(-ccfg.noise_color_max, ccfg.noise_color_max)
    if abs(a) > 1e-3:                      # tek-kutuplu renklendirme
        y = np.empty(n, dtype=complex)
        y[0] = w[0]
        for i in range(1, n):
            y[i] = a * y[i - 1] + w[i]
        w = y
    p = np.mean(np.abs(w) ** 2)
    w = w / np.sqrt(p + 1e-12)
    dc = ccfg.noise_dc_max * (rng.standard_normal() + 1j * rng.standard_normal())
    return w + dc


def build_dataset(cfg: DatasetConfig):
    """Veri setini üretir ve (X, y_mod, snr) dizilerini döndürür.

    X     : (N, 2, frame_len) float32  -> kanal 0 = I, kanal 1 = Q
    y_mod : (N,) int64                 -> modülasyon sınıf indeksi
    y_ana : (N,) int64                 -> 1=analog, 0=sayisal, -1=NOISE (maskeli)
    snr   : (N,) float32               -> dB cinsinden SNR etiketi (NOISE: 100)
    """
    scfg = cfg.signal
    rng = np.random.default_rng(cfg.seed)

    mods = list(cfg.modulations)
    snrs = list(cfg.channel.snr_db_list)
    n_per = cfg.frames_per_class_per_snr

    # sabit sps için RRC'yi bir kez hesapla; değişken sps'te her çerçevede yenile
    rrc_fixed = rrc_filter(scfg.rrc_beta, scfg.rrc_span, scfg.sps)
    rrc_cache = {scfg.sps: rrc_fixed}

    n_noise = len(snrs) * n_per if cfg.include_noise_class else 0
    total = len(mods) * len(snrs) * n_per + n_noise
    X = np.empty((total, 2, scfg.frame_len), dtype=np.float32)
    y_mod = np.empty(total, dtype=np.int64)
    y_ana = np.empty(total, dtype=np.int64)
    snr_lbl = np.empty(total, dtype=np.float32)

    k = 0
    for mi, mod in enumerate(mods):
        ana = int(ANALOG_FLAG[mod])
        for snr in snrs:
            for _ in range(n_per):
                if scfg.random_sps:
                    sps = int(rng.choice(scfg.sps_candidates))
                    fcfg = replace(scfg, sps=sps)
                    if sps not in rrc_cache:
                        rrc_cache[sps] = rrc_filter(scfg.rrc_beta, scfg.rrc_span, sps)
                    rrc = rrc_cache[sps]
                else:
                    fcfg, rrc = scfg, rrc_fixed
                clean = generate_clean_frame(mod, fcfg, rrc, rng)
                y = apply_channel(clean, snr, cfg.channel, rng)
                X[k, 0, :] = y.real
                X[k, 1, :] = y.imag
                y_mod[k] = mi
                y_ana[k] = ana
                snr_lbl[k] = snr
                k += 1

    if cfg.include_noise_class:
        noise_idx = len(mods)                # NOISE etiketi = son indeks
        mods = mods + [NOISE_CLASS]
        for _ in range(n_noise):
            w = _noise_frame(scfg, cfg.channel, rng)
            X[k, 0, :] = w.real
            X[k, 1, :] = w.imag
            y_mod[k] = noise_idx
            y_ana[k] = -1                    # analog başlığından maskelenir
            snr_lbl[k] = 100.0               # sentinel: SNR eğrisinden hariç
            k += 1

    return X, y_mod, y_ana, snr_lbl, mods


def split_indices(n: int, seed: int, ratios=(0.7, 0.15, 0.15)):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tr = int(ratios[0] * n)
    n_va = int(ratios[1] * n)
    return idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]


def save_dataset(cfg: DatasetConfig, X, y_mod, y_ana, snr_lbl, mods):
    os.makedirs(cfg.out_dir, exist_ok=True)
    tr, va, te = split_indices(len(X), cfg.seed)
    np.savez_compressed(
        os.path.join(cfg.out_dir, "amr_dataset.npz"),
        X=X, y_mod=y_mod, y_ana=y_ana, snr=snr_lbl,
        train_idx=tr, val_idx=va, test_idx=te,
        modulations=np.array(mods),
    )
    meta = {
        "n_samples": int(len(X)),
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
        "modulations": mods,
        "config": cfg.to_dict(),
    }
    with open(os.path.join(cfg.out_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta
