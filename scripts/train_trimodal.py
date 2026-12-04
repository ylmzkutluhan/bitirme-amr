"""Üç-modaliteli ağı (I/Q ⊕ yıldız-kümesi görüntüsü ⊕ DSP öznitelikleri) eğitir ve
geleneksel DSP+RF ile çift-modal (I/Q ⊕ DSP) modeline karşı kıyaslar.

Üretir:
  models/trimodal.pt
  figures/acc_vs_snr_trimodal.png
  figures/confusion_trimodal.png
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
from amr.models import MultimodalNet, TriModalNet

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(os.cpu_count() or 2)


def load(data_dir):
    d = np.load(os.path.join(data_dir, "amr_dataset.npz"), allow_pickle=True)
    f = np.load(os.path.join(data_dir, "features.npz"), allow_pickle=True)
    im = np.load(os.path.join(data_dir, "const_images.npz"), allow_pickle=True)
    X = d["X"].astype(np.float32)
    p = np.mean(X ** 2, axis=(1, 2), keepdims=True)
    X = X / np.sqrt(p + 1e-12)
    F = np.nan_to_num(f["F"].astype(np.float32))
    imgs = im["imgs"].astype(np.float32)[:, None, :, :]   # (N,1,H,H)
    return (X, F, imgs, d["y_mod"], d["y_ana"], d["snr"],
            [str(m) for m in d["modulations"]], (d["train_idx"], d["val_idx"], d["test_idx"]))


def loader(X, F, imgs, y_mod, y_ana, idx, scaler, bs, shuffle):
    ds = TensorDataset(
        torch.from_numpy(X[idx]),
        torch.from_numpy(imgs[idx]),
        torch.from_numpy(scaler.transform(F[idx]).astype(np.float32)),
        torch.from_numpy(y_mod[idx]),
        torch.from_numpy(y_ana[idx]),
    )
    return DataLoader(ds, batch_size=bs, shuffle=shuffle)


def eval_model(model, ld, tri):
    model.eval(); preds, gts, ap, ag = [], [], [], []
    with torch.no_grad():
        for xi, xg, xf, ym, ya in ld:
            if tri:
                om, oa = model(xi, xg, xf)
            else:
                om, oa = model(xi, xf)
            preds.append(om.argmax(1).numpy()); gts.append(ym.numpy())
            if oa is not None:
                ap.append(oa.argmax(1).numpy()); ag.append(ya.numpy())
    preds = np.concatenate(preds); gts = np.concatenate(gts)
    ana = (np.concatenate(ap), np.concatenate(ag)) if ap else None
    return preds, gts, ana


def train(model, tr, va, epochs, tri, name):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss(); best, best_state = 0.0, None
    for ep in range(epochs):
        model.train(); t0 = time.time()
        for xi, xg, xf, ym, ya in tr:
            opt.zero_grad()
            om, oa = (model(xi, xg, xf) if tri else model(xi, xf))
            loss = ce(om, ym) + (0.3 * ce(oa, ya) if oa is not None else 0)
            loss.backward(); opt.step()
        sch.step()
        pr, gt, _ = eval_model(model, va, tri)
        acc = accuracy_score(gt, pr)
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
        print(f"[{name}] ep {ep+1}/{epochs} val={acc*100:.1f}% ({time.time()-t0:.0f}s)")
    if best_state:
        model.load_state_dict(best_state)
    return model


def per_snr(pred, gt, snr_te, snrs):
    return [accuracy_score(gt[snr_te == s], pred[snr_te == s]) for s in snrs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default="figures")
    ap.add_argument("--models", default="models"); ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--backbone", choices=["small", "resnet18"], default="small",
                    help="yildiz-kumesi goruntu dali omurgasi")
    ap.add_argument("--skip-bimodal", action="store_true",
                    help="cift-modal egitimini atla (zaman kazanmak icin)")
    ap.add_argument("--compare", default="",
                    help="karsilastirmaya eklenecek onceki trimodal model dosyasi")
    ap.add_argument("--compare-backbone", choices=["small", "resnet18"], default="small")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.models, exist_ok=True)

    X, F, imgs, y_mod, y_ana, snr, mods, (tr_i, va_i, te_i) = load(a.data)
    scaler = StandardScaler().fit(F[tr_i])
    snrs = sorted(set(snr.tolist()))
    tr = loader(X, F, imgs, y_mod, y_ana, tr_i, scaler, a.bs, True)
    va = loader(X, F, imgs, y_mod, y_ana, va_i, scaler, a.bs, False)
    te = loader(X, F, imgs, y_mod, y_ana, te_i, scaler, a.bs, False)
    print(f"train/val/test={len(tr_i)}/{len(va_i)}/{len(te_i)} | goruntu={imgs.shape[2]}x{imgs.shape[3]}")

    # DSP + RF
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0)
    rf.fit(scaler.transform(F[tr_i]), y_mod[tr_i])
    rf_pred = rf.predict(scaler.transform(F[te_i]))
    rf_snr = per_snr(rf_pred, y_mod[te_i], snr[te_i], snrs)
    print(f"[DSP+RF] test={accuracy_score(y_mod[te_i], rf_pred)*100:.1f}%")

    # Cift-modal (I/Q + DSP) — istege bagli
    bi_snr = None
    if not a.skip_bimodal:
        bi = MultimodalNet(feat_dim=F.shape[1], n_mod=len(mods))
        bi = train(bi, tr, va, a.epochs, tri=False, name="Bimodal")
        bp, bg, _ = eval_model(bi, te, tri=False)
        bi_snr = per_snr(bp, bg, snr[te_i], snrs)
        print(f"[Bimodal] test={accuracy_score(bg, bp)*100:.1f}%")

    # Onceki modeli (overlay icin) degerlendir — yeniden egitim yok, sadece cikarim
    prior_snr = None
    if a.compare and os.path.exists(a.compare):
        ck = torch.load(a.compare, map_location="cpu")
        pm = TriModalNet(feat_dim=ck["feat_dim"], n_mod=len(ck["mods"]),
                         image_backbone=a.compare_backbone)
        pm.load_state_dict(ck["state_dict"])
        pp, pg, _ = eval_model(pm, te, tri=True)
        prior_snr = per_snr(pp, pg, snr[te_i], snrs)
        print(f"[Onceki trimodal ({a.compare_backbone})] test={accuracy_score(pg, pp)*100:.1f}%")

    # Uc-modal (I/Q + goruntu + DSP) — secili omurga
    tri = TriModalNet(feat_dim=F.shape[1], n_mod=len(mods), image_backbone=a.backbone)
    tri = train(tri, tr, va, a.epochs, tri=True, name=f"Trimodal-{a.backbone}")
    tp, tg, tana = eval_model(tri, te, tri=True)
    tri_snr = per_snr(tp, tg, snr[te_i], snrs)
    tri_acc = accuracy_score(tg, tp)
    print(f"[Trimodal-{a.backbone}] test={tri_acc*100:.1f}%")
    if tana:
        print(f"[Trimodal-{a.backbone}] analog/sayisal={accuracy_score(tana[1], tana[0])*100:.1f}%")

    torch.save({"state_dict": tri.state_dict(), "mods": mods, "feat_dim": int(F.shape[1]),
                "image_backbone": a.backbone},
               os.path.join(a.models, f"trimodal_{a.backbone}.pt"))

    # Karsilastirma
    plt.figure(figsize=(8, 5))
    plt.plot(snrs, np.array(rf_snr) * 100, "s--", label="Geleneksel DSP + RF")
    if bi_snr is not None:
        plt.plot(snrs, np.array(bi_snr) * 100, "^--", label="Çift-modal (I/Q + DSP)")
    if prior_snr is not None:
        plt.plot(snrs, np.array(prior_snr) * 100, "d--", label="Üç-modal (küçük CNN)")
    tri_label = f"Üç-modal ({'ResNet-18' if a.backbone=='resnet18' else 'küçük CNN'})"
    plt.plot(snrs, np.array(tri_snr) * 100, "o-", label=tri_label)
    plt.xlabel("SNR (dB)"); plt.ylabel("Dogruluk (%)"); plt.ylim(0, 100)
    plt.title("Modulasyon tanima — SNR karsilastirmasi")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(a.out, f"acc_vs_snr_trimodal_{a.backbone}.png"), dpi=120); plt.close()

    hi = snr[te_i] >= 6
    cm = confusion_matrix(tg[hi], tp[hi], labels=range(len(mods)))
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
    plt.title(f"Üç-modal ({a.backbone}) — hata matrisi (SNR>=6 dB)")
    plt.ylabel("Gercek"); plt.xlabel("Tahmin"); plt.tight_layout()
    plt.savefig(os.path.join(a.out, f"confusion_trimodal_{a.backbone}.png"), dpi=120); plt.close()
    print(f"\nModel -> {a.models}/trimodal_{a.backbone}.pt ; grafikler -> {a.out}/")


if __name__ == "__main__":
    main()
