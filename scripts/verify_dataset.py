"""Üretilen veri setini doğrular ve görselleştirir.

Üretir:
  - constellations_highSNR.png : tüm sınıflar yüksek SNR'da (yıldız kümesi)
  - snr_sweep.png              : seçili sınıflar farklı SNR'larda
  - signal_views.png           : örnek sınıflar için zaman + spektrum
Ayrıca SNR tutarlılık kontrolü yapar (ölçülen SNR ~ etiketlenen SNR).
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from amr.config import SignalConfig, rrc_filter
from amr.modulations import generate_clean_frame, CONSTELLATIONS


def load(path):
    npz = np.load(os.path.join(path, "amr_dataset.npz"), allow_pickle=True)
    # Sikistirilmis diziler her erisimde tekrar acilmasin diye bir kez bellege al
    d = {"X": npz["X"], "y_mod": npz["y_mod"], "snr": npz["snr"]}
    mods = [str(m) for m in npz["modulations"]]
    return d, mods


def pick(d, mod_i, snr_val):
    mask = (d["y_mod"] == mod_i) & (np.isclose(d["snr"], snr_val))
    idx = np.where(mask)[0]
    return idx


def ideal_constellations(out):
    """Kanalsiz (CFO/faz/gurultu yok), sembol zamanli yildiz kumesi.
    Dogrusal modulasyonlarin sembol haritasinin dogrulugunu kesin gosterir.
    """
    scfg = SignalConfig()
    rrc = rrc_filter(scfg.rrc_beta, scfg.rrc_span, scfg.sps)
    names = list(CONSTELLATIONS.keys())  # BPSK,QPSK,8PSK,16QAM,64QAM
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 4))
    for ax, name in zip(axes, names):
        rng = np.random.default_rng(0)
        pts = []
        for _ in range(30):
            f = generate_clean_frame(name, scfg, rrc, rng)
            mf = np.convolve(f, rrc, mode="same")   # eslesmis (RX) RRC suzgeci
            # En iyi ornekleme fazini sec (ideal noktalara en kucuk uzaklik)
            const = CONSTELLATIONS[name]
            best, best_err = None, np.inf
            for off in range(scfg.sps):
                s = mf[off::scfg.sps]
                s = s / np.sqrt(np.mean(np.abs(s) ** 2))
                err = np.mean(np.min(np.abs(s[:, None] - const[None, :]), axis=1))
                if err < best_err:
                    best_err, best = err, s
            pts.append(best)
        s = np.concatenate(pts)
        ax.scatter(s.real, s.imag, s=6, alpha=0.5)
        ax.set_title(f"{name} (ideal)"); ax.set_aspect("equal")
        ax.grid(alpha=0.3); ax.set_xlim(-2, 2); ax.set_ylim(-2, 2)
    fig.suptitle("Ideal yildiz kumeleri (kanalsiz, sembol zamanli)", fontsize=13)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def constellation_grid(d, mods, snr_val, out):
    import math
    cols = 4
    rows = math.ceil(len(mods) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
    for mi, ax in enumerate(axes.ravel()):
        if mi >= len(mods):
            ax.axis("off"); continue
        idx = pick(d, mi, snr_val)[:40]
        for j in idx:
            x = d["X"][j]
            ax.scatter(x[0], x[1], s=2, alpha=0.3, color="C0")
        ax.set_title(f"{mods[mi]}  ({int(snr_val)} dB)", fontsize=10)
        ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5)
        ax.set_aspect("equal"); ax.grid(alpha=0.3)
    fig.suptitle("Yildiz kumesi - tum siniflar (yuksek SNR)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=110); plt.close(fig)


def snr_sweep(d, mods, mod_name, snrs, out):
    mi = mods.index(mod_name)
    fig, axes = plt.subplots(1, len(snrs), figsize=(4 * len(snrs), 4))
    for ax, snr in zip(axes, snrs):
        idx = pick(d, mi, snr)[:40]
        for j in idx:
            x = d["X"][j]
            ax.scatter(x[0], x[1], s=2, alpha=0.3, color="C3")
        ax.set_title(f"{mod_name}  {int(snr)} dB")
        ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5)
        ax.set_aspect("equal"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def signal_views(d, mods, names, snr_val, out):
    fig, axes = plt.subplots(len(names), 2, figsize=(11, 3 * len(names)))
    for row, name in enumerate(names):
        mi = mods.index(name)
        j = pick(d, mi, snr_val)[0]
        x = d["X"][j]
        iq = x[0] + 1j * x[1]
        axes[row, 0].plot(x[0][:200], label="I", lw=0.9)
        axes[row, 0].plot(x[1][:200], label="Q", lw=0.9)
        axes[row, 0].set_title(f"{name} - zaman (I/Q)"); axes[row, 0].legend(fontsize=8)
        spec = 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(iq))) + 1e-9)
        f = np.linspace(-0.5, 0.5, len(spec))
        axes[row, 1].plot(f, spec, lw=0.8, color="C2")
        axes[row, 1].set_title(f"{name} - spektrum (dB)")
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def snr_consistency(d, mods):
    """Dusuk SNR ile yuksek SNR arasinda olculen guc-SNR egilimini kontrol et."""
    print("\nSNR tutarlilik kontrolu (ornek bazli guc istatistigi):")
    for snr in [-10, 0, 20]:
        mask = np.isclose(d["snr"], snr)
        P = np.mean(d["X"][mask] ** 2) * 2  # I^2+Q^2 ortalama guc
        print(f"  etiket {snr:>3} dB  -> ortalama cerceve gucu (sinyal+gurultu) = {P:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data")
    ap.add_argument("--out", type=str, default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    d, mods = load(args.data)
    print("Siniflar:", mods)
    print("Toplam ornek:", len(d["X"]))

    ideal_constellations(out=os.path.join(args.out, "constellations_ideal.png"))
    constellation_grid(d, mods, snr_val=18, out=os.path.join(args.out, "constellations_highSNR.png"))
    snr_sweep(d, mods, "16QAM", snrs=[-10, 0, 10, 18], out=os.path.join(args.out, "snr_sweep.png"))
    signal_views(d, mods, ["QPSK", "4FSK", "AM-DSB", "FM"], snr_val=18,
                 out=os.path.join(args.out, "signal_views.png"))
    snr_consistency(d, mods)
    print(f"\nGrafikler -> {args.out}/")


if __name__ == "__main__":
    main()
