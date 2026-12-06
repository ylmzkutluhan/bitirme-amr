"""Tüm veri setinden DSP özniteliklerini çıkarır, geleneksel bir sınıflandırıcı
(Random Forest) eğitir ve değerlendirir. Bu hem öznitelik aşamasını doğrular
hem de derin öğrenme modelleri için "geleneksel DSP baseline" oluşturur.

Üretir:
  data/features.npz          : F (N,D), y_mod, y_ana, snr, feature_names
  figures/acc_vs_snr_dsp.png : baseline doğruluk - SNR eğrisi
  figures/confusion_dsp.png  : yüksek SNR hata matrisi
  figures/feature_importance.png
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from amr.config import SignalConfig
from amr.preprocessing import preprocess
from amr.features import extract_all, FEATURE_NAMES


def signal_cfg_from_meta(data_dir):
    """Veri setinin üretildiği sinyal ayarlarını (özellikle random_sps) metadata'dan al."""
    scfg = SignalConfig()
    path = os.path.join(data_dir, "metadata.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            s = json.load(f).get("config", {}).get("signal", {})
        scfg = SignalConfig(
            frame_len=s.get("frame_len", scfg.frame_len),
            sps=s.get("sps", scfg.sps),
            rrc_beta=s.get("rrc_beta", scfg.rrc_beta),
            rrc_span=s.get("rrc_span", scfg.rrc_span),
            random_sps=s.get("random_sps", scfg.random_sps),
            sps_candidates=tuple(s.get("sps_candidates", scfg.sps_candidates)),
        )
    return scfg

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix


def extract(data_dir):
    npz = np.load(os.path.join(data_dir, "amr_dataset.npz"), allow_pickle=True)
    X = npz["X"]; y_mod = npz["y_mod"]; y_ana = npz["y_ana"]; snr = npz["snr"]
    mods = [str(m) for m in npz["modulations"]]
    tr, va, te = npz["train_idx"], npz["val_idx"], npz["test_idx"]
    scfg = signal_cfg_from_meta(data_dir)
    if scfg.random_sps:
        print("  (degisken sps: her cerceve icin sps kestirimi yapiliyor)")

    N = len(X)
    F = np.empty((N, len(FEATURE_NAMES)), dtype=np.float64)
    t0 = time.time()
    for i in range(N):
        x_osr, sym = preprocess(X[i], scfg)
        F[i] = extract_all(x_osr, sym)
        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{N}  ({time.time()-t0:.0f} s)")
    print(f"Oznitelik cikarimi bitti: {N} cerceve, {time.time()-t0:.0f} s")
    return F, y_mod, y_ana, snr, mods, (tr, va, te)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    F, y_mod, y_ana, snr, mods, (tr, va, te) = extract(args.data)

    # NaN/inf temizligi
    F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
    np.savez_compressed(os.path.join(args.data, "features.npz"),
                        F=F, y_mod=y_mod, y_ana=y_ana, snr=snr,
                        feature_names=np.array(FEATURE_NAMES),
                        train_idx=tr, val_idx=va, test_idx=te)

    scaler = StandardScaler().fit(F[tr])
    Fs = scaler.transform(F)

    # --- Modulasyon sin's siniflandirici (9 sinif) ---
    clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0)
    clf.fit(Fs[tr], y_mod[tr])
    pred = clf.predict(Fs[te])
    acc = accuracy_score(y_mod[te], pred)
    print(f"\n[Geleneksel DSP + RF] Modulasyon dogrulugu (tum SNR, test): {acc*100:.1f}%")

    # --- Analog/sayisal ikili siniflandirici ---
    clf_a = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0)
    clf_a.fit(Fs[tr], y_ana[tr])
    acc_a = accuracy_score(y_ana[te], clf_a.predict(Fs[te]))
    print(f"[Geleneksel DSP + RF] Analog/sayisal dogrulugu (test): {acc_a*100:.1f}%")

    # --- SNR'a gore dogruluk ---
    snrs = sorted(set(snr.tolist()))
    accs = []
    for s in snrs:
        m = (snr[te] == s)
        accs.append(accuracy_score(y_mod[te][m], pred[m]))
    plt.figure(figsize=(7, 4))
    plt.plot(snrs, np.array(accs) * 100, "o-")
    plt.xlabel("SNR (dB)"); plt.ylabel("Dogruluk (%)")
    plt.title("Geleneksel DSP + Random Forest — SNR'a gore dogruluk")
    plt.grid(alpha=0.3); plt.ylim(0, 100); plt.tight_layout()
    plt.savefig(os.path.join(args.out, "acc_vs_snr_dsp.png"), dpi=120); plt.close()

    # --- Yuksek SNR hata matrisi ---
    hi = (snr[te] >= 10)
    cm = confusion_matrix(y_mod[te][hi], pred[hi], labels=range(len(mods)))
    cmn = cm / (cm.sum(1, keepdims=True) + 1e-9)
    plt.figure(figsize=(7, 6))
    plt.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(fraction=0.046)
    plt.xticks(range(len(mods)), mods, rotation=45, ha="right")
    plt.yticks(range(len(mods)), mods)
    for i in range(len(mods)):
        for j in range(len(mods)):
            if cmn[i, j] > 0.01:
                plt.text(j, i, f"{cmn[i,j]*100:.0f}", ha="center", va="center",
                         fontsize=7, color="white" if cmn[i, j] > 0.5 else "black")
    plt.title("Hata matrisi (SNR>=10 dB) — DSP+RF")
    plt.ylabel("Gercek"); plt.xlabel("Tahmin"); plt.tight_layout()
    plt.savefig(os.path.join(args.out, "confusion_dsp.png"), dpi=120); plt.close()

    # --- Oznitelik onemleri ---
    imp = clf.feature_importances_
    order = np.argsort(imp)[::-1]
    plt.figure(figsize=(8, 4))
    plt.bar(range(len(imp)), imp[order])
    plt.xticks(range(len(imp)), [FEATURE_NAMES[i] for i in order], rotation=45, ha="right")
    plt.title("Oznitelik onemi (Random Forest)"); plt.tight_layout()
    plt.savefig(os.path.join(args.out, "feature_importance.png"), dpi=120); plt.close()

    print("\nEn onemli 5 oznitelik:",
          [FEATURE_NAMES[i] for i in order[:5]])
    print(f"Grafikler -> {args.out}/ ; oznitelikler -> {args.data}/features.npz")


if __name__ == "__main__":
    main()
