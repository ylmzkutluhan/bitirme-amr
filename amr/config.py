"""Merkezi yapılandırma ve ortak yardımcılar.

Tüm veri seti / model parametreleri buradan yönetilir. Hiçbir sihirli sayı
kodun içine gömülmez; böylece deneyler tekrarlanabilir ve raporlanabilir olur.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import numpy as np


# --- Modülasyon sınıfları --------------------------------------------------
# Sayısal set (Lai et al. 2025 ile uyumlu) + TEKNOFEST analog/sayısal ayrımı
# için FSK ve analog (AM/FM) sınıfları.
DIGITAL_LINEAR = ["BPSK", "QPSK", "8PSK", "16QAM", "64QAM"]
DIGITAL_FSK = ["2FSK", "4FSK", "GFSK"]
DIGITAL_ASK = ["OOK"]
ANALOG = ["AM-DSB", "FM"]

MODULATIONS = DIGITAL_LINEAR + DIGITAL_FSK + DIGITAL_ASK + ANALOG  # 11 sınıf

# Boş kanal / bilinmeyen dalga formu için saf-gürültü sınıfı (v0.11).
# Eğitime 12. sınıf olarak eklendiğinde model "ortada sinyal yok" diyebilir;
# böylece gürültüyü zorla bir modülasyona atama (sahte alarm) sorunu çözülür.
NOISE_CLASS = "NOISE"

# Analog/sayısal üst etiketi (ikinci bir sınıflandırma görevi için işe yarar).
# NOISE ne analog ne sayısaldır -> -1 (eğitimde analog başlığı kaybından maskelenir).
ANALOG_FLAG = {m: (m in ANALOG) for m in MODULATIONS}
ANALOG_FLAG[NOISE_CLASS] = -1


@dataclass
class SignalConfig:
    """Üretilen her çerçevenin temel sinyal parametreleri."""
    frame_len: int = 1024          # çerçeve başına kompleks örnek sayısı
    sps: int = 8                   # sembol başına örnek (oversampling) — nominal
    rrc_beta: float = 0.35         # RRC roll-off
    rrc_span: int = 8              # RRC filtre uzunluğu (sembol)
    fs: float = 1.0                # normalize örnekleme hızı (cycles/sample ref.)
    # --- v0.11: değişken sembol hızı (bilinmeyen baud'a dayanıklılık) ---
    # Opsiyoneldir (varsayılan kapalı) ki mevcut sabit-sps hattı birebir korunsun.
    random_sps: bool = False       # üretimde her çerçeveye rastgele sps ata
    sps_candidates: tuple = (4, 6, 8, 12, 16)  # üretim/kestirim aday kümesi

    @property
    def symbol_rate(self) -> float:
        return self.fs / self.sps


@dataclass
class ChannelConfig:
    """Kanal bozulmaları. Hepsi açılıp kapatılabilir / sınırları ayarlanabilir."""
    snr_db_list: tuple = tuple(range(-10, 21, 2))   # -10..+20 dB, 2 dB adım
    cfo_max: float = 0.01          # maks. taşıyıcı frekans kayması (cycles/sample)
    phase_random: bool = True      # rastgele başlangıç fazı
    apply_cfo: bool = True
    apply_awgn: bool = True
    # --- v0.6: gerçekçilik zenginleştirmeleri ---
    apply_fading: bool = True       # çok-yollu (multipath) sönümleme
    fading_max_taps: int = 3        # en fazla kaç yol (tap)
    fading_max_delay: int = 6       # maks. gecikme (örnek)
    apply_timing: bool = True       # kesirli örnek zamanlama ofseti
    timing_max: float = 0.5         # maks. kesirli gecikme (örnek)
    # --- v0.7: gerçek SDR ön-uç (RX) bozulmaları (ör. ADRV9009) ---
    apply_iq_imbalance: bool = True
    iq_amp_max: float = 0.1         # genlik dengesizliği (±)
    iq_phase_max_deg: float = 5.0   # faz dengesizliği (derece, ±)
    apply_dc: bool = True
    dc_max: float = 0.05            # DC ofset büyüklüğü (sinyal gücüne göre)
    # --- v0.11: saf-gürültü (NOISE) sınıfı için gerçekçilik ---
    noise_dc_max: float = 0.05      # gürültü çerçevesine hafif DC sızıntısı
    noise_color_max: float = 0.4    # hafif renklendirme (AR(1) katsayısı, ±)


@dataclass
class DatasetConfig:
    frames_per_class_per_snr: int = 100   # hızlı doğrulama; tam set için büyüt
    include_noise_class: bool = True      # v0.11: eğitime NOISE (12.) sınıfı ekle
    seed: int = 2026
    out_dir: str = "data"
    signal: SignalConfig = field(default_factory=SignalConfig)
    channel: ChannelConfig = field(default_factory=ChannelConfig)
    modulations: tuple = tuple(MODULATIONS)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["channel"]["snr_db_list"] = list(self.channel.snr_db_list)
        d["modulations"] = list(self.modulations)
        return d


# --- RRC (Root Raised Cosine) darbe şekillendirme filtresi ------------------
def rrc_filter(beta: float, span: int, sps: int) -> np.ndarray:
    """Kök yükseltilmiş kosinüs filtresi (birim enerjiye normalize)."""
    N = span * sps
    t = (np.arange(-N / 2, N / 2 + 1)) / sps
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if np.isclose(ti, 0.0):
            h[i] = 1.0 - beta + 4 * beta / np.pi
        elif beta > 0 and np.isclose(abs(ti), 1.0 / (4 * beta)):
            h[i] = (beta / np.sqrt(2)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta))
            )
        else:
            num = (np.sin(np.pi * ti * (1 - beta))
                   + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta)))
            den = np.pi * ti * (1 - (4 * beta * ti) ** 2)
            h[i] = num / den
    h /= np.sqrt(np.sum(h ** 2))
    return h
