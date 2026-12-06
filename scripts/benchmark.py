"""Model karmaşıklığı ve çıkarım gecikmesi ölçümü (sahaya uygunluk için).

Parametre sayısı, model boyutu ve CPU'da tek-çerçeve çıkarım gecikmesini raporlar.
ZCU102 ARM Cortex-A53 gerçek gecikmesi farklı olacaktır; bu CPU ölçümü bir vekildir.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amr.models import TriModalNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/trimodal_resnet18.pt")
    ap.add_argument("--onnx", default="", help="verilirse ONNX modelinin gecikmesi de olculur")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()

    ck = torch.load(a.model, map_location="cpu")
    model = TriModalNet(feat_dim=ck["feat_dim"], n_mod=len(ck["mods"]),
                        image_backbone=ck.get("image_backbone", "small"))
    model.load_state_dict(ck["state_dict"]); model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6
    print(f"Model: uc-modal ({ck.get('image_backbone','small')})")
    print(f"  Parametre sayisi : {n_params:,}")
    print(f"  Model boyutu     : {size_mb:.2f} MB (float32)")

    xi = torch.randn(1, 2, 1024); xg = torch.randn(1, 1, 32, 32)
    xf = torch.randn(1, ck["feat_dim"])
    with torch.no_grad():
        for _ in range(10):
            model(xi, xg, xf)                      # ısınma
        t0 = time.time()
        for _ in range(a.n):
            model(xi, xg, xf)
        dt = (time.time() - t0) / a.n * 1000
    print(f"  Cikarim gecikmesi: {dt:.2f} ms/cerceve (PyTorch CPU, tek cerceve)")
    print(f"  Verim            : {1000/dt:.0f} cerceve/s")

    # --- İstege bagli: ONNX Runtime gecikmesi ---
    if a.onnx:
        import onnxruntime as ort
        sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
        feeds = {"iq": xi.numpy(), "image": xg.numpy(), "features": xf.numpy()}
        for _ in range(10):
            sess.run(None, feeds)                  # ısınma
        t0 = time.time()
        for _ in range(a.n):
            sess.run(None, feeds)
        dto = (time.time() - t0) / a.n * 1000
        osize = os.path.getsize(a.onnx) / 1e6
        print(f"\nONNX ({os.path.basename(a.onnx)}, {osize:.1f} MB):")
        print(f"  Cikarim gecikmesi: {dto:.2f} ms/cerceve (ONNX Runtime CPU)")
        print(f"  Verim            : {1000/dto:.0f} cerceve/s")


if __name__ == "__main__":
    main()
