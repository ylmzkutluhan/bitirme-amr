"""PyTorch modelleri.

- IQResNet1D : ham I/Q (2 x L) için 1B residual CNN gövdesi (ResNet-18 ruhunda,
  CPU'da eğitilebilecek kadar kompakt).
- FeatureMLP : kümülan + anlık istatistik vektörü için küçük MLP.
- MultimodalNet : IQResNet1D ⊕ FeatureMLP füzyonu; iki başlık (modülasyon + analog/sayısal).
- LightCNN1D : yalnız I/Q kullanan hafif baseline.

Not: Yıldız-kümesi görüntüsü üzerinde 2B ResNet-18/50 (Lai et al. tarzı) ağır
GPU işidir; mimari aynı kalacak şekilde GPU'lu makinede eklenir. Buradaki asıl
özgün katkı, derin I/Q öznitelikleri ile geleneksel DSP kümülanlarının
öznitelik-seviyesinde füzyonudur.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResBlock1D(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(cin, cout, 5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(cout)
        self.conv2 = nn.Conv1d(cout, cout, 5, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(cout)
        self.act = nn.ReLU(inplace=True)
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(
                nn.Conv1d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm1d(cout),
            )

    def forward(self, x):
        idt = x if self.down is None else self.down(x)
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(y + idt)


class IQResNet1D(nn.Module):
    """2 x L girişten emb_dim boyutlu gömme üretir."""
    def __init__(self, emb_dim=128, widths=(16, 32, 64, 128)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, widths[0], 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(widths[0]), nn.ReLU(inplace=True),
            nn.MaxPool1d(3, stride=2, padding=1),
        )
        blocks = []
        cin = widths[0]
        for i, w in enumerate(widths):
            stride = 1 if i == 0 else 2
            blocks.append(ResBlock1D(cin, w, stride=stride))
            blocks.append(ResBlock1D(w, w))
            cin = w
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(cin, emb_dim)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x).squeeze(-1)
        return self.act(self.fc(x))


class FeatureMLP(nn.Module):
    def __init__(self, in_dim, emb_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(64, emb_dim), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class MultimodalNet(nn.Module):
    def __init__(self, feat_dim, n_mod, iq_emb=128, feat_emb=32):
        super().__init__()
        self.iq = IQResNet1D(emb_dim=iq_emb)
        self.feat = FeatureMLP(feat_dim, emb_dim=feat_emb)
        fused = iq_emb + feat_emb
        self.head = nn.Sequential(
            nn.Linear(fused, 64), nn.ReLU(inplace=True), nn.Dropout(0.3),
        )
        self.mod_head = nn.Linear(64, n_mod)      # modülasyon (9 sınıf)
        self.ana_head = nn.Linear(64, 2)          # analog/sayısal

    def forward(self, x_iq, x_feat):
        z = torch.cat([self.iq(x_iq), self.feat(x_feat)], dim=1)
        h = self.head(z)
        return self.mod_head(h), self.ana_head(h)


class ConstCNN2D(nn.Module):
    """Yıldız-kümesi görüntüsü (1 x H x H) için küçük 2B CNN gövdesi."""
    def __init__(self, emb_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(64, emb_dim)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.fc(self.net(x).flatten(1)))


class ResBlock2D(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout),
            )

    def forward(self, x):
        idt = x if self.down is None else self.down(x)
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(y + idt)


class ConstResNet18(nn.Module):
    """Yıldız-kümesi görüntüsü için gerçek ResNet-18 topolojisi (4 aşama x 2 blok).
    CPU'da eğitilebilmesi için kanal genişliği azaltıldı; tam genişlik GPU'da.
    """
    def __init__(self, emb_dim=64, widths=(32, 64, 128, 256)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, widths[0], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True),
        )
        blocks, cin = [], widths[0]
        for i, w in enumerate(widths):
            stride = 1 if i == 0 else 2
            blocks += [ResBlock2D(cin, w, stride=stride), ResBlock2D(w, w)]
            cin = w
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, emb_dim)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.act(self.fc(self.pool(x).flatten(1)))


class TriModalNet(nn.Module):
    """I/Q (1B ResNet) ⊕ yıldız-kümesi görüntüsü (2B CNN/ResNet-18) ⊕ DSP öznitelikleri (MLP)."""
    def __init__(self, feat_dim, n_mod, iq_emb=128, img_emb=64, feat_emb=32,
                 image_backbone="small"):
        super().__init__()
        self.iq = IQResNet1D(emb_dim=iq_emb)
        if image_backbone == "resnet18":
            self.img = ConstResNet18(emb_dim=img_emb)
        else:
            self.img = ConstCNN2D(emb_dim=img_emb)
        self.feat = FeatureMLP(feat_dim, emb_dim=feat_emb)
        fused = iq_emb + img_emb + feat_emb
        self.head = nn.Sequential(
            nn.Linear(fused, 96), nn.ReLU(inplace=True), nn.Dropout(0.3),
        )
        self.mod_head = nn.Linear(96, n_mod)
        self.ana_head = nn.Linear(96, 2)

    def forward(self, x_iq, x_img, x_feat):
        z = torch.cat([self.iq(x_iq), self.img(x_img), self.feat(x_feat)], dim=1)
        h = self.head(z)
        return self.mod_head(h), self.ana_head(h)


class LightCNN1D(nn.Module):
    """Yalnız I/Q kullanan hafif baseline (füzyonun katkısını ölçmek için)."""
    def __init__(self, n_mod):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 32, 7, stride=2, padding=3), nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(64, n_mod)

    def forward(self, x_iq, x_feat=None):
        z = self.net(x_iq).squeeze(-1)
        return self.fc(z), None
