"""Bozulmasız (temiz) baseband I/Q çerçeve üreticileri.

Her üretici birim ortalama güce normalize edilmiş, karmaşık (complex64) bir
baseband çerçeve döndürür. Kanal bozulmaları (AWGN, CFO, faz) ayrı bir adımda
`channel.py` içinde uygulanır — böylece aynı temiz sinyal farklı SNR'larda
tekrar kullanılabilir ve kod test edilebilir kalır.
"""
from __future__ import annotations

import numpy as np

from .config import SignalConfig, rrc_filter


# --- Yıldız kümeleri (birim ortalama güce normalize) -----------------------
def _psk(order: int) -> np.ndarray:
    k = np.arange(order)
    # BPSK reel eksende (konvansiyonel); QPSK/8PSK icin pi/order Gray dizilimi
    offset = 0.0 if order == 2 else np.pi / order
    pts = np.exp(1j * (2 * np.pi * k / order + offset))
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))


def _qam(order: int) -> np.ndarray:
    m = int(np.sqrt(order))
    levels = np.arange(-(m - 1), m, 2)
    re, im = np.meshgrid(levels, levels)
    pts = (re + 1j * im).ravel().astype(complex)
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))


CONSTELLATIONS = {
    "BPSK": _psk(2),
    "QPSK": _psk(4),
    "8PSK": _psk(8),
    "16QAM": _qam(16),
    "64QAM": _qam(64),
}


def _normalize_power(x: np.ndarray) -> np.ndarray:
    p = np.mean(np.abs(x) ** 2)
    if p > 0:
        x = x / np.sqrt(p)
    return x


def _lowpass_message(n: int, rng: np.random.Generator, bw_frac: float = 0.1) -> np.ndarray:
    """Analog modülasyon için bant-sınırlı rastgele mesaj işareti m(t) in [-1,1]."""
    msg = rng.standard_normal(n)
    # Basit FFT tabanlı ideal alçak geçiren süzgeç
    M = np.fft.rfft(msg)
    cutoff = int(len(M) * bw_frac)
    M[cutoff:] = 0
    msg = np.fft.irfft(M, n=n)
    msg = msg / (np.max(np.abs(msg)) + 1e-12)
    return msg


# --- Doğrusal sayısal modülasyonlar (PSK / QAM) ----------------------------
def _gen_linear(mod: str, cfg: SignalConfig, rrc: np.ndarray,
                rng: np.random.Generator) -> np.ndarray:
    const = CONSTELLATIONS[mod]
    n_sym = cfg.frame_len // cfg.sps + cfg.rrc_span + 4
    idx = rng.integers(0, len(const), size=n_sym)
    syms = const[idx]

    up = np.zeros(n_sym * cfg.sps, dtype=complex)
    up[:: cfg.sps] = syms
    shaped = np.convolve(up, rrc, mode="same")

    start = (cfg.rrc_span // 2) * cfg.sps
    frame = shaped[start:start + cfg.frame_len]
    return _normalize_power(frame)


# --- M-FSK -----------------------------------------------------------------
def _gen_fsk(mod: str, cfg: SignalConfig, rng: np.random.Generator) -> np.ndarray:
    order = 2 if mod == "2FSK" else 4
    n_sym = cfg.frame_len // cfg.sps + 2
    idx = rng.integers(0, order, size=n_sym)

    # Simetrik frekans sapmaları; sembol hızının yarısıyla ayrılır
    deviations = (2 * np.arange(order) - (order - 1)) * (cfg.symbol_rate / 2.0)
    n = np.arange(cfg.sps)
    chunks = []
    phase = 0.0
    for s in idx:
        f = deviations[s]
        ph = phase + 2 * np.pi * f * n / cfg.fs
        chunks.append(np.exp(1j * ph))
        phase = ph[-1] + 2 * np.pi * f / cfg.fs  # faz sürekliliği
    sig = np.concatenate(chunks)[: cfg.frame_len]
    return _normalize_power(sig)


# --- GFSK (Gauss süzgeçli sürekli-fazlı FSK) -------------------------------
def _gaussian_pulse(bt: float, sps: int, span: int = 4) -> np.ndarray:
    """BT çarpımına göre Gauss darbe şekli (birim alana normalize)."""
    t = np.arange(-span * sps, span * sps + 1) / sps
    alpha = np.sqrt(np.log(2) / 2) / bt
    g = (np.sqrt(np.pi) / alpha) * np.exp(-(np.pi ** 2) * (t ** 2) / (alpha ** 2))
    return g / np.sum(g)


def _gen_gfsk(cfg: SignalConfig, rng: np.random.Generator, bt: float = 0.5) -> np.ndarray:
    n_sym = cfg.frame_len // cfg.sps + 8
    bits = rng.integers(0, 2, size=n_sym) * 2 - 1          # NRZ ±1
    up = np.repeat(bits, cfg.sps).astype(float)
    g = _gaussian_pulse(bt, cfg.sps)
    shaped = np.convolve(up, g, mode="same")               # Gauss düzleştirme
    h = 0.5                                                 # modülasyon indeksi
    phase = np.pi * h * np.cumsum(shaped) / cfg.sps
    sig = np.exp(1j * phase)[: cfg.frame_len]
    return _normalize_power(sig)


# --- OOK (On-Off Keying / 2-ASK) -------------------------------------------
def _gen_ook(cfg: SignalConfig, rrc: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n_sym = cfg.frame_len // cfg.sps + cfg.rrc_span + 4
    bits = rng.integers(0, 2, size=n_sym).astype(float)    # {0,1} genlik
    up = np.zeros(n_sym * cfg.sps, dtype=complex)
    up[:: cfg.sps] = bits
    shaped = np.convolve(up, rrc, mode="same")
    start = (cfg.rrc_span // 2) * cfg.sps
    frame = shaped[start:start + cfg.frame_len]
    return _normalize_power(frame)


# --- Analog: AM-DSB ve FM --------------------------------------------------
def _gen_am_dsb(cfg: SignalConfig, rng: np.random.Generator) -> np.ndarray:
    m = _lowpass_message(cfg.frame_len, rng)
    mod_index = 0.8
    sig = (1.0 + mod_index * m).astype(complex)  # gerçek zarf (DSB + taşıyıcı)
    return _normalize_power(sig)


def _gen_fm(cfg: SignalConfig, rng: np.random.Generator) -> np.ndarray:
    m = _lowpass_message(cfg.frame_len, rng)
    kf = 0.05  # frekans sapma kazancı (normalize)
    phase = 2 * np.pi * kf * np.cumsum(m)
    sig = np.exp(1j * phase)
    return _normalize_power(sig)


# --- Genel arayüz ----------------------------------------------------------
def generate_clean_frame(mod: str, cfg: SignalConfig, rrc: np.ndarray,
                         rng: np.random.Generator) -> np.ndarray:
    if mod in CONSTELLATIONS:
        return _gen_linear(mod, cfg, rrc, rng)
    if mod in ("2FSK", "4FSK"):
        return _gen_fsk(mod, cfg, rng)
    if mod == "GFSK":
        return _gen_gfsk(cfg, rng)
    if mod == "OOK":
        return _gen_ook(cfg, rrc, rng)
    if mod == "AM-DSB":
        return _gen_am_dsb(cfg, rng)
    if mod == "FM":
        return _gen_fm(cfg, rng)
    raise ValueError(f"Bilinmeyen modülasyon: {mod}")
