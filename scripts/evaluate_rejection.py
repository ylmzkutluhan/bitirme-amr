"""Gürültü/bilinmeyen sinyal reddi ve güven kalibrasyonu (saha güvenliği).

Yeniden eğitim/veri üretimi GEREKTİRMEZ; mevcut eğitilmiş modelle çalışır.

Üretir:
  - figures/accuracy_vs_coverage.png : düşük güvenli tahminler reddedilince doğruluk artışı
  - figures/noise_vs_signal_conf.png : saf gürültü vs gerçek sinyal güven dağılımı
Ve önerilen bir güven eşiği + o eşikte gürültü reddi / sinyal kaybı raporlar.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amr.config import SignalConfig, NOISE_CLASS
from amr.preprocessing import preprocess
from amr.features import extract_all
from amr.representations import constellation_image
from amr.predict import spectral_flatness
from amr.models import TriModalNet


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def load_model(model_path, scaler_path):
    ck = torch.load(model_path, map_location="cpu")
    m = TriModalNet(feat_dim=ck["feat_dim"], n_mod=len(ck["mods"]),
                    image_backbone=ck.get("image_backbone", "small"))
    m.load_state_dict(ck["state_dict"]); m.eval()
    sc = np.load(scaler_path)
    return m, ck["mods"], sc["mean"], sc["std"], bool(ck.get("random_sps", False))


@torch.no_grad()
def model_conf(m, Xiq, imgs, F):
    out, _ = m(torch.from_numpy(Xiq).float(),
               torch.from_numpy(imgs).float(),
               torch.from_numpy(F).float())
    p = softmax(out.numpy())
    return p.argmax(1), p.max(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default="figures")
    ap.add_argument("--model", default="models/trimodal_resnet18.pt")
    ap.add_argument("--scaler", default="models/feature_scaler.npz")
    ap.add_argument("--noise", type=int, default=400)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    d = np.load(os.path.join(a.data, "amr_dataset.npz"), allow_pickle=True)
    F_all = np.nan_to_num(np.load(os.path.join(a.data, "features.npz"))["F"].astype(np.float32))
    imgs_all = np.load(os.path.join(a.data, "const_images.npz"))["imgs"].astype(np.float32)[:, None]
    te = d["test_idx"]; y = d["y_mod"][te]
    X = d["X"][te].astype(np.float32)
    X = X / np.sqrt(np.mean(X ** 2, axis=(1, 2), keepdims=True) + 1e-12)

    m, mods, mean, std, random_sps = load_model(a.model, a.scaler)
    has_noise = NOISE_CLASS in mods
    noise_idx = mods.index(NOISE_CLASS) if has_noise else -1

    # gerçek sinyaller (NOISE sınıfı hariç) üzerinde sınıflandırma başarısı
    if has_noise:
        sig_mask = y != noise_idx
        X, y = X[sig_mask], y[sig_mask]
        te_sig = te[sig_mask]
    else:
        te_sig = te
    Fte = ((F_all[te_sig] - mean) / (std + 1e-12)).astype(np.float32)
    pred, conf = model_conf(m, X, imgs_all[te_sig], Fte)
    correct = (pred == y)
    print(f"Sinyal siniflandirma dogrulugu (NOISE haric): {correct.mean()*100:.1f}%  (N={len(y)})")
    print(f"Modelde NOISE sinifi: {'VAR' if has_noise else 'YOK'}")

    # --- Dogruluk vs kapsama (dusuk guvenliyi reddet) ---
    order = np.argsort(-conf)
    cov = np.linspace(0.1, 1.0, 19)
    accs = [correct[order[:max(1, int(c*len(order)))]].mean() for c in cov]
    plt.figure(figsize=(7, 4))
    plt.plot(cov * 100, np.array(accs) * 100, "o-")
    plt.xlabel("Kapsama (%) — en guvenli tahminler tutulur")
    plt.ylabel("Tutulanlarin dogrulugu (%)")
    plt.title("Dogruluk vs kapsama (guven esigiyle reddetme)")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "accuracy_vs_coverage.png"), dpi=120); plt.close()

    # --- Saf gurultu uretip modele ver ---
    scfg = SignalConfig(random_sps=random_sps)  # on-isleme modelin sps moduyla uyumlu
    rng = np.random.default_rng(0)
    niq = np.empty((a.noise, 2, scfg.frame_len), np.float32)
    nimg = np.empty((a.noise, 1, 32, 32), np.float32)
    nF = np.empty((a.noise, F_all.shape[1]), np.float32)
    nflat = np.empty(a.noise, np.float32)
    sflat = np.empty(len(y), np.float32)
    for i in range(a.noise):
        z = (rng.standard_normal(scfg.frame_len) + 1j * rng.standard_normal(scfg.frame_len))
        x2 = np.stack([z.real, z.imag]).astype(np.float32)
        x2 /= np.sqrt(np.mean(x2 ** 2) + 1e-12)
        niq[i] = x2
        xo, sym = preprocess(x2, scfg)
        nF[i] = extract_all(xo, sym)
        nimg[i, 0] = constellation_image(sym, bins=32)
        nflat[i] = spectral_flatness(xo)
    nF = np.nan_to_num((nF - mean) / (std + 1e-12)).astype(np.float32)
    npred, nconf = model_conf(m, niq, nimg, nF)
    # gerçek sinyal çerçevelerinin spektral düzlüğü (yanlış-ret oranı için)
    for i in range(len(y)):
        xo, _ = preprocess(X[i], scfg)
        sflat[i] = spectral_flatness(xo)

    plt.figure(figsize=(7, 4))
    plt.hist(conf, bins=30, alpha=0.6, density=True, label="Gercek sinyal")
    plt.hist(nconf, bins=30, alpha=0.6, density=True, label="Saf gurultu")
    plt.xlabel("Maks. softmax guveni"); plt.ylabel("Yogunluk")
    plt.title("Guven dagilimi: gercek sinyal vs gurultu")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "noise_vs_signal_conf.png"), dpi=120); plt.close()

    # --- GERÇEK gürültü reddi: NN NOISE sınıfı + DSP spektral-düzlük kapısı ---
    print("\n=== Bos kanal / gurultu reddi (gercek metrik) ===")
    if has_noise:
        nn_rej = (npred == noise_idx).mean()
        sig_as_noise = (pred == noise_idx).mean()  # sinyali yanlışlıkla NOISE deme
        print(f"NN NOISE sinifi      : gurultunun %{nn_rej*100:.0f}'i NOISE olarak reddedildi; "
              f"gercek sinyalin %{sig_as_noise*100:.1f}'i yanlislikla NOISE")
    for g in [0.45, 0.50, 0.55]:
        dsp_rej = (nflat >= g).mean()
        dsp_false = (sflat >= g).mean()
        print(f"DSP kapisi (duzluk>={g}): gurultunun %{dsp_rej*100:.0f}'i reddedildi; "
              f"gercek sinyalin %{dsp_false*100:.1f}'i yanlis reddedildi")
    if has_noise:
        g = 0.50
        combo_rej = ((npred == noise_idx) | (nflat >= g)).mean()
        print(f"BIRLESIK (NOISE veya duzluk>={g}): gurultunun %{combo_rej*100:.0f}'i reddedildi")

    # --- Güven eşiği = gerçek sinyaller arasında SEÇİCİ sınıflandırma ---
    print("\n=== Secici siniflandirma (sadece gercek sinyaller; gurultu reddi DEGIL) ===")
    print("Esik  | Sinyal tutma | Tutulan dogruluk")
    for T in [0.5, 0.6, 0.7, 0.8, 0.9]:
        sig_keep = (conf >= T).mean()
        kept_acc = correct[conf >= T].mean() if (conf >= T).any() else 0
        print(f" {T:.2f} | {sig_keep*100:11.0f}% | {kept_acc*100:13.1f}%")
    print("\nGrafikler ->", a.out)


if __name__ == "__main__":
    main()
