"""Eğitilmiş üç-modal modeli ONNX'e aktarır (ZCU102/ARM veya başka hedeflerde
PyTorch'suz çalıştırmak için) ve PyTorch ile ONNX çıktılarının sayısal olarak
eşleştiğini doğrular.

Kullanım:
    python scripts/export_onnx.py --model models/trimodal_resnet18.pt
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amr.models import TriModalNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/trimodal_resnet18.pt")
    ap.add_argument("--out", default="models/trimodal.onnx")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()

    ck = torch.load(a.model, map_location="cpu")
    feat_dim = ck["feat_dim"]
    model = TriModalNet(feat_dim=feat_dim, n_mod=len(ck["mods"]),
                        image_backbone=ck.get("image_backbone", "small"))
    model.load_state_dict(ck["state_dict"]); model.eval()

    # Örnek girişler (batch = 1): I/Q (2x1024), görüntü (1x32x32), öznitelik (feat_dim)
    xi = torch.randn(1, 2, 1024)
    xg = torch.randn(1, 1, 32, 32)
    xf = torch.randn(1, feat_dim)

    # dynamo=False: ağırlıkları gömülü tek dosya üretir (dağıtım için taşınabilir)
    torch.onnx.export(
        model, (xi, xg, xf), a.out,
        input_names=["iq", "image", "features"],
        output_names=["mod_logits", "ana_logits"],
        dynamic_axes={"iq": {0: "batch"}, "image": {0: "batch"},
                      "features": {0: "batch"},
                      "mod_logits": {0: "batch"}, "ana_logits": {0: "batch"}},
        opset_version=a.opset, dynamo=False,
    )
    # olası harici veri dosyasını temizle (tek dosya garantisi)
    if os.path.exists(a.out + ".data"):
        os.remove(a.out + ".data")
    print(f"ONNX kaydedildi -> {a.out}")

    # --- Doğrulama: PyTorch vs ONNX Runtime ---
    import onnxruntime as ort
    sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        tm, ta = model(xi, xg, xf)
    om, oa = sess.run(None, {"iq": xi.numpy(), "image": xg.numpy(),
                             "features": xf.numpy()})
    dm = float(np.max(np.abs(tm.numpy() - om)))
    da = float(np.max(np.abs(ta.numpy() - oa)))
    print(f"Maks. fark  modulasyon: {dm:.2e}  analog/sayisal: {da:.2e}")
    ok = dm < 1e-4 and da < 1e-4
    print("Dogrulama:", "BASARILI (PyTorch ile eslesiyor)" if ok else "FARK VAR")
    size_mb = os.path.getsize(a.out) / 1e6
    print(f"ONNX boyutu: {size_mb:.1f} MB | siniflar: {ck['mods']}")


if __name__ == "__main__":
    main()
