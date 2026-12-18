# -*- coding: utf-8 -*-
"""

"""
from __future__ import annotations

import io
from typing import Callable, List, Tuple

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, resample_poly

FS = 44100


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _butter(cut: float, btype: str, fs: int = FS, order: int = 8):
    return butter(order, cut / (fs / 2.0), btype, output="sos")


def awgn(y: np.ndarray, snr: float = 20.0, seed: int = 0) -> np.ndarray:
    """加高斯白噪声：论文 30/20/15 dB。"""
    rng = np.random.default_rng(seed)
    p_sig = float(np.mean(y ** 2))
    sigma = np.sqrt(p_sig / (10 ** (snr / 10.0)))
    return y + rng.normal(0.0, sigma, size=y.shape)


def resample(y: np.ndarray, target_fs: int = 22050, fs: int = FS) -> np.ndarray:
    """重采样：先下采样到 target_fs 再上采样回 44.1 kHz（论文做法）。"""
    down = resample_poly(y, target_fs, fs)
    return resample_poly(down, fs, target_fs)


def requantize(y: np.ndarray, bits: int = 8) -> np.ndarray:
    """重量化：8/24 bit 再回到 16 bit。"""
    peak = float(np.max(np.abs(y))) or 1.0
    z = y / peak                                   # 归一化到 [-1,1]
    levels = 2 ** (bits - 1)
    z = np.round(z * levels) / levels
    return z * peak


def lowpass(y: np.ndarray, cutoff: float = 4000.0, zero_phase: bool = True) -> np.ndarray:
    """低通滤波：论文 4 kHz / 500 Hz。zero_phase=True 时用零相位滤波（无附加时延）。"""
    sos = _butter(cutoff, "low")
    return sosfiltfilt(sos, y) if zero_phase else sosfilt(sos, y)


def highpass(y: np.ndarray, cutoff: float = 200.0, zero_phase: bool = True) -> np.ndarray:
    sos = _butter(cutoff, "high")
    return sosfiltfilt(sos, y) if zero_phase else sosfilt(sos, y)


def amplitude_scaling(y: np.ndarray, gain: float = 0.8) -> np.ndarray:
    """幅度缩放：0.8 / 1.2（前面板的音量调节）。"""
    return y * gain


def echo(y: np.ndarray, delay_ms: float = 100.0, decay: float = 0.4) -> np.ndarray:
    """加回声：论文 (50 ms, 5%) 与 (300 ms, 40%)。"""
    d = int(FS * delay_ms / 1000.0)
    out = y.copy()
    out[d:] += decay * y[:-d] if d > 0 else 0.0
    return out


def crop(y: np.ndarray, ratio: float = 0.1, seed: int = 0) -> np.ndarray:
    """随机裁剪：随机去掉 ratio 比例的点（论文 10%~40%）。"""
    rng = np.random.default_rng(seed)
    n_drop = int(len(y) * ratio)
    if n_drop <= 0:
        return y.copy()
    idx = np.sort(rng.choice(len(y), n_drop, replace=False))
    keep = np.ones(len(y), dtype=bool)
    keep[idx] = False
    return y[keep]


def shift(y: np.ndarray, samples: int = 10) -> np.ndarray:
    """平移攻击：整体右移若干采样点（论文 5~150 点）。"""
    if samples == 0:
        return y.copy()
    out = np.zeros_like(y)
    if samples > 0:
        out[samples:] = y[:-samples]
    else:
        out[:samples] = y[-samples:]
    return out


def mp3(y: np.ndarray, bitrate: int = 128, fs: int = FS) -> np.ndarray:
    """MP3 压缩：wav -> mp3 -> wav（论文 128/112/64/32 kbps）。"""
    import lameenc
    import soundfile as sf

    pcm = np.clip(y, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)

    enc = lameenc.Encoder()
    enc.set_bit_rate(bitrate)
    enc.set_in_sample_rate(fs)
    enc.set_channels(1)
    enc.set_quality(2)
    data = enc.encode(pcm16.tobytes())
    data += enc.flush()

    dec, sr = sf.read(io.BytesIO(data), dtype="float64")
    dec = np.asarray(dec).reshape(-1)
    if sr != fs:                                   # 理论上不会发生
        dec = resample_poly(dec, fs, sr)
    # MP3 编解码有固定时延（约 1100 点），对齐到原长度
    return dec[: len(y)]


def mp3_delay_compensated(y: np.ndarray, bitrate: int = 128, fs: int = FS,
                          reference: np.ndarray | None = None) -> np.ndarray:
    """MP3 压缩 + 用互相关估计并补偿编解码时延（用于区分"时延失配"与"量化失配"）。"""
    z = mp3(y, bitrate, fs)
    ref = y if reference is None else reference[: len(y)]
    n = min(len(z), len(ref))
    a = np.asarray(z[:n], dtype=np.float64)
    b = np.asarray(ref[:n], dtype=np.float64)
    corr = np.fft.irfft(np.fft.rfft(a, 2 * n) * np.conj(np.fft.rfft(b, 2 * n)))
    lag = int(np.argmax(corr[:n]))
    if lag > n // 2:
        lag -= n
    out = np.zeros_like(z)
    if lag >= 0:
        out[: len(z) - lag] = z[lag:]
    else:
        out[-lag:] = z[: len(z) + lag]
    return out


def wechat_like(y: np.ndarray, fs: int = FS) -> np.ndarray:
    """模拟"微信语音二次压缩"：重采样到 16 kHz + 64 kbps MP3 + 再 32 kbps，
    并叠加端到端的随机时延（加分项用它做"真实场景失效"实验）。"""
    z = resample_poly(y, 16000, fs)
    z = mp3(z, 64, 16000)
    z = mp3(z, 32, 16000)
    z = resample_poly(z, fs, 16000)
    return z[: len(y)]


# --------------------------------------------------------------------------- #
# 统一攻击清单（报告表格与柱状图的顺序直接由这里决定）
# --------------------------------------------------------------------------- #
def attack_list() -> List[Tuple[str, str, Callable[[np.ndarray], np.ndarray], bool]]:
    """返回 [(分组, 名称, 攻击函数, 是否为"无攻击"基线)]。"""
    return [
        ("无攻击", "原始（未攻击）", lambda y: y.copy(), True),

        ("噪声", "AWGN 30 dB", lambda y: awgn(y, 30), False),
        ("噪声", "AWGN 20 dB", lambda y: awgn(y, 20), False),
        ("噪声", "AWGN 15 dB", lambda y: awgn(y, 15), False),

        ("重采样", "重采样 22050 Hz", lambda y: resample(y, 22050), False),
        ("重采样", "重采样 11025 Hz", lambda y: resample(y, 11025), False),
        ("重采样", "重采样 8000 Hz", lambda y: resample(y, 8000), False),

        ("重量化", "重量化 8 bit", lambda y: requantize(y, 8), False),
        ("重量化", "重量化 24 bit", lambda y: requantize(y, 24), False),

        ("滤波", "低通 4 kHz", lambda y: lowpass(y, 4000), False),
        ("滤波", "低通 500 Hz", lambda y: lowpass(y, 500), False),
        ("滤波", "高通 200 Hz", lambda y: highpass(y, 200), False),

        ("幅度", "幅度×0.8", lambda y: amplitude_scaling(y, 0.8), False),
        ("幅度", "幅度×1.2", lambda y: amplitude_scaling(y, 1.2), False),

        ("回声", "回声 50ms/5%", lambda y: echo(y, 50, 0.05), False),
        ("回声", "回声 300ms/40%", lambda y: echo(y, 300, 0.40), False),

        ("裁剪", "裁剪 10%", lambda y: crop(y, 0.10), False),
        ("裁剪", "裁剪 20%", lambda y: crop(y, 0.20), False),
        ("裁剪", "裁剪 30%", lambda y: crop(y, 0.30), False),

        ("平移", "平移 5 点", lambda y: shift(y, 5), False),
        ("平移", "平移 10 点", lambda y: shift(y, 10), False),
        ("平移", "平移 50 点", lambda y: shift(y, 50), False),
        ("平移", "平移 150 点", lambda y: shift(y, 150), False),

        ("MP3", "MP3 128 kbps", lambda y: mp3(y, 128), False),
        ("MP3", "MP3 112 kbps", lambda y: mp3(y, 112), False),
        ("MP3", "MP3 64 kbps", lambda y: mp3(y, 64), False),
        ("MP3", "MP3 32 kbps", lambda y: mp3(y, 32), False),

        ("MP3+时延补偿", "MP3 128k + 时延补偿", lambda y: mp3_delay_compensated(y, 128), False),
        ("MP3+时延补偿", "MP3 64k + 时延补偿", lambda y: mp3_delay_compensated(y, 64), False),
        ("MP3+时延补偿", "MP3 32k + 时延补偿", lambda y: mp3_delay_compensated(y, 32), False),

        ("真实场景", "微信式二次压缩", lambda y: wechat_like(y), False),
    ]