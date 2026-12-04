"""Veri setini üretip diske kaydeden komut satırı betiği.

Kullanım:
    python scripts/make_dataset.py --frames 100 --out data
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from amr.config import DatasetConfig
from amr.dataset import build_dataset, save_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=100,
                    help="sınıf ve SNR başına çerçeve sayısı")
    ap.add_argument("--out", type=str, default="data")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    cfg = DatasetConfig(frames_per_class_per_snr=args.frames,
                        out_dir=args.out, seed=args.seed)

    t0 = time.time()
    X, y_mod, y_ana, snr, mods = build_dataset(cfg)
    meta = save_dataset(cfg, X, y_mod, y_ana, snr, mods)
    dt = time.time() - t0

    print(f"Uretildi: {meta['n_samples']} ornek  ({dt:.1f} s)")
    print(f"  train/val/test = {meta['n_train']}/{meta['n_val']}/{meta['n_test']}")
    print(f"  X sekli = {X.shape}  (N, 2, frame_len)")
    print(f"  siniflar = {mods}")
    print(f"  SNR = {list(cfg.channel.snr_db_list)} dB")
    print(f"  kayit -> {os.path.join(args.out, 'amr_dataset.npz')}")


if __name__ == "__main__":
    main()
