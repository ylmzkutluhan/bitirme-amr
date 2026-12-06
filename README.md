# SDR Tabanlı Derin Öğrenme ile Otomatik Modülasyon Tanıma (AMR)

EE491/492 bitirme projesi + TEKNOFEST Elektronik Harp "Parametre Çıkarımı".
Multimodal füzyon: ResNet-18 (I/Q + yıldız kümesi) ⊕ yüksek dereceli kümülan /
anlık istatistik öznitelikleri.

## Kurulum
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## GitHub'a yükleme (Claude Code'a aktarmak için)
Klasörün içinde:
```bash
git init && git add . && git commit -m "AMR projesi"
gh repo create bitirme-amr --private --source=. --push   # gh CLI varsa
# veya: GitHub'da boş repo aç, sonra:
# git remote add origin https://github.com/<kullanici>/bitirme-amr.git
# git branch -M main && git push -u origin main
```
Veri (`data/`) .gitignore'da; karşı tarafta `make_dataset.py` + `make_images.py` +
`extract_features.py` ile yeniden üretilir.

## Dizin yapısı
```
bitirme_amr/
  amr/
    config.py        # tüm parametreler + RRC filtresi (tek doğruluk kaynağı)
    modulations.py   # 9 modülasyon için temiz baseband I/Q üreticileri
    channel.py       # faz, CFO, AWGN (SNR) bozulmaları
    dataset.py       # veri seti kurma, bölme, kaydetme
  scripts/
    make_dataset.py  # veri setini üret ve kaydet
    verify_dataset.py# doğrulama + görselleştirme
  data/              # üretilen .npz + metadata.json
  figures/           # doğrulama grafikleri
```

## Kullanım
```bash
# Hızlı doğrulama seti (sınıf & SNR başına 100 çerçeve = 14.400 örnek)
python scripts/make_dataset.py --frames 100 --out data
python scripts/verify_dataset.py --data data --out figures

# Tam eğitim seti (sınıf & SNR başına 800 çerçeve ≈ 115.200 örnek)
python scripts/make_dataset.py --frames 800 --out data_full
```

## Sınıflar (11)
BPSK, QPSK, 8PSK, 16QAM, 64QAM, 2FSK, 4FSK, GFSK, OOK, AM-DSB, FM
(Lai et al. 2025 sayısal seti + TEKNOFEST analog/sayısal ayrımı + ISM'de sık
görülen GFSK/OOK.)

## Kanal gerçekçiliği (v0.6–v0.7)
Her çerçeveye uygulanır (config'den kapatılabilir): çok-yollu Rayleigh sönümleme,
kesirli örnek zamanlama ofseti, taşıyıcı frekans kayması (CFO), rastgele faz,
**alıcı IQ dengesizliği** ve **DC ofset** (gerçek SDR ön-ucu, ör. ADRV9009), AWGN.
Bu, veriyi sahaya ve ADALM-Pluto kayıtlarına yaklaştırır.

## Dağıtıma hazır tahmin (v0.7)
`amr/predict.py` → `Predictor`: ham bir I/Q kaydından doğrudan sonuç verir
(TEKNOFEST ED "parametre çıkarımı" görevine karşılık):
```python
from amr.predict import Predictor
p = Predictor("models/trimodal_resnet18.pt", "models/feature_scaler.npz")
r = p.predict(iq_complex)   # modulation, confidence, analog, carrier_offset,
                            # occupied_bw_99, rel_power_db, uncertain, top3
```
- Güven eşiğin altındaysa `uncertain=True` → sahada gürültü/bilinmeyeni
  körü körüne etiketlememek için kritik.
- Hız/boyut: 3.25M parametre, 13 MB, ~3.8 ms/çerçeve (CPU) — hafif, saha uyumlu.
```bash
python scripts/predict_demo.py    # tahmin arayüzü demosu
python scripts/benchmark.py       # parametre/boyut/gecikme
```

## Dağıtım: ONNX export (v0.9)
Eğitilen modeli PyTorch'suz hedeflerde (ZCU102/ARM vb.) çalıştırmak için:
```bash
python scripts/export_onnx.py --model models/trimodal_resnet18.pt
```
Tek dosyalı `models/trimodal.onnx` (gömülü ağırlık, ~13 MB) üretir ve PyTorch ile
sayısal eşleşmeyi onnxruntime ile doğrular (fark ~1e-6). Girişler: `iq` (N×2×1024),
`image` (N×1×32×32), `features` (N×15); çıkışlar: `mod_logits`, `ana_logits`.

## Saha güvenliği: gürültü/bilinmeyen reddi (v0.10)
Sahada gürültüyü veya bilinmeyen sinyali körü körüne etiketlememek için güven
eşiğiyle reddetme. Yeniden eğitim gerektirmez:
```bash
python scripts/evaluate_rejection.py --model models/trimodal_resnet18.pt
```
Saf gürültüyü modele verip güven dağılımını çıkarır, doğruluk-vs-kapsama eğrisini
ve çeşitli eşiklerde (gürültü reddi / sinyal tutma / tutulan doğruluk) tablosunu
üretir → uygun operasyonel eşik seçilir. ONNX çıkarımı PyTorch'tan ~3 kat hızlı
(`benchmark.py --onnx models/trimodal.onnx` ile ölçülür).

## Eğitim ipuçları (GPU / çökmeye dayanıklı)
- `train_trimodal.py` GPU'yu **otomatik algılar** (`Cihaz: cuda/cpu`).
- Her epoch sonunda checkpoint yazılır; kopma olursa `--resume` ile devam eder.
- Tam veri seti (211k) CPU'da saatler sürer → **`COLAB.md`**'deki ücretsiz GPU
  yolunu kullan (dakikalar). `--skip-bimodal` tek model eğitir (yarı süre),
  CPU'da `--bs 256` bs=64'ten hızlıdır.

## Veri formatı
`amr_dataset.npz` içinde:
- `X` : (N, 2, 1024) float32 — kanal 0 = I, kanal 1 = Q
- `y_mod` : (N,) int64 — modülasyon sınıf indeksi
- `snr` : (N,) float32 — dB
- `train_idx / val_idx / test_idx`, `modulations`

## Tasarım ilkeleri
- Tek config kaynağı; kodda sihirli sayı yok → tekrarlanabilir deney.
- Sinyal gücü 1'e normalize → hedef SNR için gürültü gücü tam `1/SNR_lin`.
- Temiz üretim ile kanal bozulması ayrık → test edilebilir, yeniden kullanılabilir.

## Yol haritası
- [x] Veri seti üreteci + doğrulama
- [x] Öznitelik çıkarımı (kümülanlar + anlık istatistikler) + geleneksel DSP baseline
- [x] Multimodal ResNet-18 (I/Q ⊕ DSP füzyonu) + hafif CNN baseline + eğitim/değerlendirme
- [ ] Yıldız-kümesi görüntüsü 2B dalı (yüksek SNR mertebe ayrımını güçlendirmek için)
- [ ] ResNet-50 karşılaştırması + tam veri seti ile GPU eğitimi
- [x] SDR ön-uç bozulmaları (IQ dengesizliği + DC) + dağıtıma hazır Predictor
- [x] GPU eğitimi + checkpoint/resume; ONNX export (ZCU102/ARM dağıtımı)
- [x] Gürültü/bilinmeyen reddi + güven kalibrasyonu (saha güvenliği)
- [ ] Değişken sembol hızı / bilinmeyen bant genişliği (gerçekçilik)
- [ ] ADALM-Pluto ile gerçek RF doğrulama (donanım hazır olunca)

## Tam veri seti sonucu (211.200 örnek, RTX 4050 GPU)
Üç-modal (gerçek ResNet-18), gerçekçi kanal (fading+timing), 11 sınıf:
test doğruluğu **%84.5**, analog/sayısal **%99.5** (DSP+RF baseline %64.1).
GPU'da ~21–32 s/epoch. ONNX Runtime çıkarımı ~1.4 ms/çerçeve (PyTorch'un ~3 katı hızlı).

## Çalıştırma sırası
```bash
python scripts/make_dataset.py --frames 100     # 1) veri seti
python scripts/verify_dataset.py                # 2) veri doğrulama grafikleri
python scripts/extract_features.py              # 3) öznitelik + geleneksel baseline
python scripts/make_images.py                   # 4) yıldız-kümesi görüntüleri
python scripts/train.py --epochs 25             # 5a) çift-modal (I/Q + DSP)
python scripts/train_trimodal.py --epochs 20    # 5b) üç-modal (görüntü dalı küçük CNN)
python scripts/train_trimodal.py --backbone resnet18 --epochs 15 \
       --compare models/trimodal_small.pt       # 5c) üç-modal (gerçek ResNet-18 omurga)
```

## Mevcut sonuçlar
Görüntü dalı neden ResNet-18: projenin amacı hafif ama güçlü model
(ResNet-50'nin ~yarısı maliyet). I/Q dalı zaten 1B-ResNet; görüntü dalı da
gerçek ResNet-18 topolojisine (`ConstResNet18`) yükseltildi.

**v0.5 — temiz kanal, 9 sınıf, 14.400 örnek (CPU):**
| Yöntem | Doğruluk |
|---|---|
| Geleneksel DSP + Random Forest | %69.5 |
| Çift-modal (I/Q ⊕ DSP) | %78.7 |
| Üç-modal — gerçek ResNet-18 | **%82.0** |

**v0.7 — gerçekçi kanal + SDR ön-uç (fading+timing+IQ dengesizliği+DC), 11 sınıf:**
| Yöntem | Doğruluk |
|---|---|
| Geleneksel DSP + Random Forest | %61.4 |
| **Üç-modal — gerçek ResNet-18** | **%75.2** |

- IQ dengesizliği + DC ofset eklenmesine rağmen doğruluk korundu (%75.1→%75.2)
  → model gerçek SDR ön-uç artefaktlarına **dayanıklı** öğrendi.

- Gerçekçi bozulmalar altında derin modelin DSP'ye üstünlüğü **büyüyor**
  (fark +12.5 → +13.7). Sönümleme/zamanlama el-yapımı kümülanları daha çok vuruyor.
- Yeni sınıflar yüksek SNR'da temiz ayrışıyor: GFSK %94, OOK %95. Analog/sayısal %98.5.
- Tek zorlu çift: 16QAM↔64QAM (fading altında doğası gereği).

- Üç-modal her iki tek-modaliteyi de geçiyor → **füzyon hipotezi doğrulandı**.
- Analog/sayısal ayrımı (üç-modal, ikinci başlık): **%99.9**.
- Düşük SNR'da (−10…−2 dB) derin dallar DSP'yi büyük farkla geçiyor.
- Yıldız-kümesi dalı yüksek-SNR mertebe ayrımını düzeltti: 16QAM doğruluğu
  (SNR≥6 dB) çift-modalde %41 iken üç-modalde **%89**; 64QAM %88 → %93.
- Üç-modal artık hem düşük hem yüksek SNR'da en iyi (bkz. acc_vs_snr_trimodal.png).

Eğitilmiş modeller: `models/multimodal.pt` (çift-modal), `models/trimodal.pt`.
Tam veri seti (~115k) + ResNet-50 karşılaştırması GPU'lu makinede çalıştırılmalı.

---

## v0.11 — saha güvenliği: boş-kanal reddi + değişken sembol hızı

Önceki sürümlerde model, antende yayın yokken bile gürültüyü zorla bir
modülasyona atıyordu (sahte alarm). v0.11 bunu iki bağımsız mekanizmayla çözer:

1. **NOISE (12.) sınıfı** — eğitime saf-gürültü çerçeveleri eklenir (AWGN +
   hafif renklendirme + DC sızıntısı). Model artık "sinyal yok" diyebilir.
   `make_dataset.py` ile varsayılan açık (`--no-noise-class` ile kapatılır).
2. **DSP spektral-düzlük kapısı** — NN'den bağımsız, `predict.py` içinde. Beyaz
   gürültünün spektral düzlüğü ~0.54; gerçek sinyaller <0.05. Eşik (varsayılan
   0.5) üstü anında "boş kanal" olarak işaretlenir.

Ayrıca **değişken sembol hızı** (opsiyonel, `make_dataset.py --random-sps`):
üretimde her çerçeveye farklı sps atanır; `preprocess` aday-arama (zamanlama
göz-açıklığı) ile sps'i kestirir. Model dosyasına `random_sps` bayrağı yazılır,
`Predictor` bunu otomatik algılar. **Not:** değişken-sps, baş doğruluğu
etkileyebilir; benimsemeden önce sabit-sps sürümle A/B karşılaştırın.

`predict()` artık `no_signal`, `p_noise`, `spectral_flatness`, `dsp_gate_noise`
alanlarını da döndürür. `evaluate_rejection.py` gerçek gürültü reddini (NN NOISE
+ DSP kapısı) ve ayrı olarak seçici-sınıflandırma eğrisini raporlar.

> **Önemli düzeltme:** `accuracy_vs_coverage` eğrisi *gürültü reddi değil*,
> gerçek sinyaller arasında **seçici sınıflandırma** başarısıdır (belirsizleri
> eleyerek doğruluğu artırma). Boş-kanal reddi yalnızca NOISE sınıfı + DSP
> kapısıyla ölçülür.
