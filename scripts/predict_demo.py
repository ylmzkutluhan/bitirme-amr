"""Dağıtıma hazır Predictor arayüzünün demosu: test setinden rastgele kayıtlar
alır, modülasyon + güven + analog/sayısal + taşıyıcı/bant/güç tahminini gösterir.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amr.predict import Predictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="models/trimodal_resnet18.pt")
    ap.add_argument("--scaler", default="models/feature_scaler.npz")
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()

    d = np.load(os.path.join(a.data, "amr_dataset.npz"), allow_pickle=True)
    mods = [str(m) for m in d["modulations"]]
    te = d["test_idx"]
    pred = Predictor(a.model, a.scaler)

    rng = np.random.default_rng(0)
    idx = rng.choice(te, size=a.n, replace=False)
    print(f"{'Gercek':8s} {'SNR':>4s} | {'Tahmin':8s} {'Guven':>6s} "
          f"{'A/S':>4s} {'f_c':>8s} {'OBW':>7s} {'Guc':>7s}  {'durum'}")
    print("-" * 78)
    correct = 0
    for i in idx:
        iq = d["X"][i][0] + 1j * d["X"][i][1]
        r = pred.predict(iq)
        truth = mods[d["y_mod"][i]]
        ok = (r["modulation"] == truth)
        correct += ok
        print(f"{truth:8s} {int(d['snr'][i]):>4d} | {r['modulation']:8s} "
              f"{r['confidence']*100:>5.0f}% "
              f"{'A' if r['analog'] else 'S':>4s} "
              f"{r['carrier_offset']:>+8.4f} {r['occupied_bw_99']:>7.3f} "
              f"{r['rel_power_db']:>6.1f}dB  "
              f"{'BELIRSIZ' if r['uncertain'] else ('dogru' if ok else 'YANLIS')}")
    print("-" * 78)
    print(f"Dogru: {correct}/{a.n}  (f_c ve OBW normalize; Hz icin fs ile carpin)")


if __name__ == "__main__":
    main()
