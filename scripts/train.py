"""Multimodal ResNet-18 (I/Q ⊕ DSP öznitelikleri) ve hafif I/Q baseline'i eğitir;
geleneksel DSP+RF baseline'i ile SNR'a göre karşılaştırır.

Üretir:
  models/multimodal.pt
  figures/acc_vs_snr_compare.png
  figures/confusion_multimodal.png
"""
import argparse
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amr.models import MultimodalNet, LightCNN1D

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(os.cpu_count() or 2)


def load(data_dir):
    d = np.load(os.path.join(data_dir, "amr_dataset.npz"), allow_pickle=True)
    f = np.load(os.path.join(data_dir, "features.npz"), allow_pickle=True)
    X = d["X"].astype(np.float32)
    # cerceve basi birim guce normalize et
    p = np.mean(X ** 2, axis=(1, 2), keepdims=True)
    X = X / np.sqrt(p + 1e-12)
    y_mod = d["y_mod"]; y_ana = d["y_ana"]; snr = d["snr"]
    mods = [str(m) for m in d["modulations"]]
    tr, va, te = d["train_idx"], d["val_idx"], d["test_idx"]
    F = np.nan_to_num(f["F"].astype(np.float32))
    return X, F, y_mod, y_ana, snr, mods, (tr, va, te)


def make_loader(X, F, y_mod, y_ana, idx, scaler, bs, shuffle):
    ds = TensorDataset(
        torch.from_numpy(X[idx]),
        torch.from_numpy(scaler.transform(F[idx]).astype(np.float32)),
        torch.from_numpy(y_mod[idx]),
        torch.from_numpy(y_ana[idx]),
    )
    return DataLoader(ds, batch_size=bs, shuffle=shuffle)


def evaluate(model, loader):
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for xi, xf, ym, ya in loader:
            out, _ = model(xi, xf)
            preds.append(out.argmax(1).numpy()); gts.append(ym.numpy())
    return np.concatenate(preds), np.concatenate(gts)


def train_model(model, tr_loader, va_loader, epochs, multitask, name):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss()
    best, best_state = 0.0, None
    for ep in range(epochs):
        model.train(); t0 = time.time()
        for xi, xf, ym, ya in tr_loader:
            opt.zero_grad()
            out_m, out_a = model(xi, xf)
            loss = ce(out_m, ym)
            if multitask and out_a is not None:
                loss = loss + 0.3 * ce(out_a, ya)
            loss.backward(); opt.step()
        sched.step()
        pred, gt = evaluate(model, va_loader)
        acc = accuracy_score(gt, pred)
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
        print(f"[{name}] epoch {ep+1}/{epochs}  val_acc={acc*100:.1f}%  ({time.time()-t0:.0f}s)")
    if best_state:
        model.load_state_dict(best_state)
    return model, best


def per_snr_acc(pred, gt, snr_te, snrs):
    return [accuracy_score(gt[snr_te == s], pred[snr_te == s]) for s in snrs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--models", default="models")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=256)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True); os.makedirs(args.models, exist_ok=True)

    X, F, y_mod, y_ana, snr, mods, (tr, va, te) = load(args.data)
    scaler = StandardScaler().fit(F[tr])
    snrs = sorted(set(snr.tolist()))
    print(f"train/val/test = {len(tr)}/{len(va)}/{len(te)}  | siniflar={len(mods)}  | oznitelik={F.shape[1]}")

    tr_l = make_loader(X, F, y_mod, y_ana, tr, scaler, args.bs, True)
    va_l = make_loader(X, F, y_mod, y_ana, va, scaler, args.bs, False)
    te_l = make_loader(X, F, y_mod, y_ana, te, scaler, args.bs, False)

    # 1) Geleneksel DSP + RF baseline (SNR egrisi icin)
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0)
    rf.fit(scaler.transform(F[tr]), y_mod[tr])
    rf_pred = rf.predict(scaler.transform(F[te]))
    rf_snr = per_snr_acc(rf_pred, y_mod[te], snr[te], snrs)
    print(f"[DSP+RF] test acc = {accuracy_score(y_mod[te], rf_pred)*100:.1f}%")

    # 2) Hafif I/Q baseline
    light = LightCNN1D(len(mods))
    light, _ = train_model(light, tr_l, va_l, args.epochs, multitask=False, name="LightCNN")
    lp, lg = evaluate(light, te_l)
    light_snr = per_snr_acc(lp, lg, snr[te], snrs)
    print(f"[LightCNN] test acc = {accuracy_score(lg, lp)*100:.1f}%")

    # 3) Multimodal ResNet-18 (I/Q + DSP oznitelik fuzyonu)
    mm = MultimodalNet(feat_dim=F.shape[1], n_mod=len(mods))
    mm, _ = train_model(mm, tr_l, va_l, args.epochs, multitask=True, name="Multimodal")
    mp, mg = evaluate(mm, te_l)
    mm_snr = per_snr_acc(mp, mg, snr[te], snrs)
    mm_acc = accuracy_score(mg, mp)
    print(f"[Multimodal] test acc = {mm_acc*100:.1f}%")

    # analog/sayisal dogrulugu (multimodal)
    mm.eval(); ana_p, ana_g = [], []
    with torch.no_grad():
        for xi, xf, ym, ya in te_l:
            _, oa = mm(xi, xf)
            ana_p.append(oa.argmax(1).numpy()); ana_g.append(ya.numpy())
    ana_acc = accuracy_score(np.concatenate(ana_g), np.concatenate(ana_p))
    print(f"[Multimodal] analog/sayisal acc = {ana_acc*100:.1f}%")

    torch.save({"state_dict": mm.state_dict(), "mods": mods,
                "feat_dim": int(F.shape[1])},
               os.path.join(args.models, "multimodal.pt"))

    # --- Karsilastirma grafigi ---
    plt.figure(figsize=(8, 5))
    plt.plot(snrs, np.array(rf_snr) * 100, "s--", label="Geleneksel DSP + RF")
    plt.plot(snrs, np.array(light_snr) * 100, "^--", label="Hafif CNN (yalniz I/Q)")
    plt.plot(snrs, np.array(mm_snr) * 100, "o-", label="Multimodal ResNet-18 (I/Q + DSP)")
    plt.xlabel("SNR (dB)"); plt.ylabel("Dogruluk (%)"); plt.ylim(0, 100)
    plt.title("Modulasyon tanima dogrulugu — SNR karsilastirmasi")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(args.out, "acc_vs_snr_compare.png"), dpi=120); plt.close()

    # --- Multimodal hata matrisi (SNR>=6 dB) ---
    hi = snr[te] >= 6
    cm = confusion_matrix(mg[hi], mp[hi], labels=range(len(mods)))
    cmn = cm / (cm.sum(1, keepdims=True) + 1e-9)
    plt.figure(figsize=(7, 6))
    plt.imshow(cmn, cmap="Blues", vmin=0, vmax=1); plt.colorbar(fraction=0.046)
    plt.xticks(range(len(mods)), mods, rotation=45, ha="right")
    plt.yticks(range(len(mods)), mods)
    for i in range(len(mods)):
        for j in range(len(mods)):
            if cmn[i, j] > 0.01:
                plt.text(j, i, f"{cmn[i,j]*100:.0f}", ha="center", va="center",
                         fontsize=7, color="white" if cmn[i, j] > 0.5 else "black")
    plt.title("Multimodal — hata matrisi (SNR>=6 dB)")
    plt.ylabel("Gercek"); plt.xlabel("Tahmin"); plt.tight_layout()
    plt.savefig(os.path.join(args.out, "confusion_multimodal.png"), dpi=120); plt.close()

    print(f"\nModel -> {args.models}/multimodal.pt ; grafikler -> {args.out}/")


if __name__ == "__main__":
    main()
