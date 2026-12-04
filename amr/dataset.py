"""Veri seti oluşturma: tüm (modülasyon, SNR) kombinasyonları için çerçeve
üretir, bölme (train/val/test) yapar ve metaveriyle birlikte diske kaydeder.
"""
from __future__ import annotations

import json
import os
import numpy as np

from .config import DatasetConfig, rrc_filter, ANALOG_FLAG
from .modulations import generate_clean_frame
from .channel import apply_channel


def build_dataset(cfg: DatasetConfig):
    """Veri setini üretir ve (X, y_mod, snr) dizilerini döndürür.

    X     : (N, 2, frame_len) float32  -> kanal 0 = I, kanal 1 = Q
    y_mod : (N,) int64                 -> modülasyon sınıf indeksi
    snr   : (N,) float32               -> dB cinsinden SNR etiketi
    """
    scfg = cfg.signal
    rrc = rrc_filter(scfg.rrc_beta, scfg.rrc_span, scfg.sps)
    rng = np.random.default_rng(cfg.seed)

    mods = list(cfg.modulations)
    snrs = list(cfg.channel.snr_db_list)
    n_per = cfg.frames_per_class_per_snr

    total = len(mods) * len(snrs) * n_per
    X = np.empty((total, 2, scfg.frame_len), dtype=np.float32)
    y_mod = np.empty(total, dtype=np.int64)
    y_ana = np.empty(total, dtype=np.int64)   # 1 = analog, 0 = sayisal
    snr_lbl = np.empty(total, dtype=np.float32)

    k = 0
    for mi, mod in enumerate(mods):
        ana = int(ANALOG_FLAG[mod])
        for snr in snrs:
            for _ in range(n_per):
                clean = generate_clean_frame(mod, scfg, rrc, rng)
                y = apply_channel(clean, snr, cfg.channel, rng)
                X[k, 0, :] = y.real
                X[k, 1, :] = y.imag
                y_mod[k] = mi
                y_ana[k] = ana
                snr_lbl[k] = snr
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
