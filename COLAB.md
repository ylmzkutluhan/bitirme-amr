# Google Colab'da ücretsiz GPU ile eğitim

Laptopta CPU'da tam veri seti (211k) saatler sürer ve donma riski var.
Colab'ın ücretsiz T4 GPU'sunda eğitim **dakikalar** sürer.

## 1) GPU runtime aç
colab.research.google.com → yeni notebook → **Runtime → Change runtime type → T4 GPU**.

## 2A) Hızlı yol — hazır veriyi Drive'dan kullan (önerilen)
PC'nde zaten ürettiğin `data/amr_dataset.npz`, `data/features.npz`,
`data/const_images.npz` dosyalarını Google Drive'a (ör. `MyDrive/bitirme_data/`) yükle.
Sonra Colab'da:
```python
from google.colab import drive; drive.mount('/content/drive')
!git clone https://github.com/ylmzkutluhan/bitirme-amr.git
%cd bitirme-amr
!pip install -q torch scikit-learn scipy matplotlib numpy
!mkdir -p data && cp /content/drive/MyDrive/bitirme_data/*.npz data/
!python scripts/train_trimodal.py --backbone resnet18 --skip-bimodal --epochs 20 --bs 256
```
Öznitelik çıkarımı (en uzun adım) atlanır; sadece GPU eğitimi çalışır.

## 2B) Sıfırdan — veriyi Colab'da üret
```python
!git clone https://github.com/ylmzkutluhan/bitirme-amr.git
%cd bitirme-amr
!pip install -q torch scikit-learn scipy matplotlib numpy
!python scripts/make_dataset.py --frames 1200     # ~2.5 dk
!python scripts/extract_features.py               # CPU-bağımlı, ~30 dk
!python scripts/make_images.py                    # ~6 dk
!python scripts/train_trimodal.py --backbone resnet18 --skip-bimodal --epochs 20 --bs 256
```

## 3) Eğitilen modeli indir
```python
from google.colab import files
files.download('models/trimodal_resnet18.pt')
files.download('models/feature_scaler.npz')
```

## Notlar
- Betik GPU'yu otomatik algılar (`Cihaz: cuda ...` yazar).
- `--skip-bimodal` ile sadece üç-modal eğitilir (iki model değil → yarı süre).
- Her epoch sonunda `models/..._ckpt.pt` yazılır; kopma olursa `--resume` ile
  kaldığı yerden devam eder.
- Repo private ise: geçici public yap ya da klasörü Colab'a elle yükle.
