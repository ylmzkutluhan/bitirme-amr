"""Her çerçeve için yıldız-kümesi görüntüsünü önceden hesaplayıp kaydeder.
Ön-işleme (eşleşmiş süzgeç + kaba CFO düzeltme + sembol zamanlama) features ile
aynıdır; indeks sırası veri seti ile birebir aynı tutulur.

Üretir: data/const_images.npz  (imgs: (N, bins, bins) float32)
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amr.config import SignalConfig
from amr.preprocessing import preprocess
from amr.representations import constellation_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--bins", type=int, default=32)
    args = ap.parse_args()

    npz = np.load(os.path.join(args.data, "amr_dataset.npz"), allow_pickle=True)
    X = npz["X"]
    scfg = SignalConfig()

    N = len(X)
    imgs = np.empty((N, args.bins, args.bins), dtype=np.float32)
    t0 = time.time()
    for i in range(N):
        _, sym = preprocess(X[i], scfg)
        imgs[i] = constellation_image(sym, bins=args.bins)
        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{N}  ({time.time()-t0:.0f} s)")
    np.savez_compressed(os.path.join(args.data, "const_images.npz"), imgs=imgs,
                        bins=args.bins)
    print(f"Yildiz-kumesi goruntuleri kaydedildi: {imgs.shape} -> {args.data}/const_images.npz "
          f"({time.time()-t0:.0f} s)")


if __name__ == "__main__":
    main()
