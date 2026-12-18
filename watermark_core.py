# -*- coding: utf-8 -*-
"""
鲁棒音频水印核心算法
================================================================

【复现对象】
    M. Yamni, H. Karmouni, M. Sayyouri, H. Qjidaa,
    "Robust audio watermarking scheme based on fractional Charlier moment
     transform and dual tree complex wavelet transform",
    Expert Systems with Applications 203 (2022) 117325.

【论文第 5 节的流程】
    分段(N×M/4 段) -> 每段 3 级 DTCWT -> 取低频近似系数 A3 -> 切成 4 份
    -> 每份做 FrCMT -> 计算相对能量 E -> 用步长 Δ 对 E 做量化，嵌入 4 bit
    -> 逆 FrCMT -> 逆 DTCWT -> 拼接得到带水印音频

【本项目的工程化映射（报告"复现策略与妥协"一节直接引用）】
    1) DTCWT      -> SWT（平稳/非抽取小波变换，3 级，无下采样）
                     DTCWT 的核心诉求是"平移不变"；SWT 不做二抽取，同样
                     具有平移不变性，且 PyWavelets 直接提供可逆实现，
                     不需要手工实现 Kingsbury 双树滤波器组。
    2) FrCMT      -> DCT。FrCMT 依赖分数阶 Charlier 矩，没有开源实现；
                     DCT 与矩变换同为正交变换，起"能量集中 + 可逆"的作用。
    3) 相对能量量化 -> 把每段的近似系数切成 8 份：前 4 份为载体，后 4 份只
                     提供参考能量 Eref。对每个载体份计算相对能量
                     Q = Ea / (Ea + Eref)（即论文式 (30)(31) 的"相对能量"），
                     再用 QIM 量化 Q 并解析反解目标能量、按 sqrt 缩放系数，
                     使量化"嵌入即精确"，干净音频 BER = 0。

【对外接口（与前端约定）】
    watermarked_audio = embed(original_audio, sr, text)
    text              = extract(attacked_audio, sr)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pywt
from scipy.fft import dct, idct

try:
    from scipy.signal import resample_poly
except Exception:  # pragma: no cover
    resample_poly = None

# --------------------------------------------------------------------------- #
# 全局参数（报告"参数设置"一节逐条引用）
# --------------------------------------------------------------------------- #
FS_DEFAULT = 44100        # 内部统一采样率 (Hz)
SEG_LEN = 2048            # 每个音频段的采样点数：一段承载 4 bit
N_SECTIONS = 8            # 每段近似系数切成 8 份：前 4 份为载体，后 4 份作参考能量
WAVELET = "db4"           # 小波基（近对称、支撑短、重构误差小）
LEVEL = 3                 # 分解级数（论文为 3 级）
STEP = 0.08               # 量化步长 Δ（相对能量比例域）：SNR≈24 dB，兼顾听觉不可感知与抗攻击
CARRIERS = (0, 1, 2, 3)    # 载波份（被修改）
REFS = (4, 5, 6, 7)        # 参考份（不被修改，提供相对能量的分母）
BITS_PER_SEG = len(CARRIERS)  # 每段承载 4 bit
REDUNDANCY_MAX = 5        # 整段重复次数上限（软判决融合 + 擦除）
SYNC = 0b10110101         # 8 bit 同步头
HEADER_BITS = 40          # 同步头 8 + 长度 16 + CRC 16
SILENCE_RATIO = 0.02      # 段能量低于"全曲中位段能量"的该比例时视为静音（擦除，不嵌不判）


# --------------------------------------------------------------------------- #
# 一、载荷编解码：文字 <-> 比特
# --------------------------------------------------------------------------- #
def _crc16(data: bytes) -> int:
    """CRC-16/CCITT：提取时判断解出的文字是否可信。"""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def _int_to_bits(value: int, width: int) -> List[int]:
    return [(value >> (width - 1 - i)) & 1 for i in range(width)]


def _bits_to_int(bits: Sequence[int]) -> int:
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def text_to_bits(text: str) -> List[int]:
    """文字 -> 比特流：同步头(8) + 长度(16) + UTF-8 数据 + CRC-16(16)。"""
    payload = text.encode("utf-8")
    if not payload:
        raise ValueError("水印文字不能为空。")
    if len(payload) > 0xFFFF:
        raise ValueError("水印文字过长（上限 65535 字节）。")
    bits = _int_to_bits(SYNC, 8) + _int_to_bits(len(payload), 16)
    for byte in payload:
        bits += _int_to_bits(byte, 8)
    return bits + _int_to_bits(_crc16(payload), 16)


def bits_to_text(bits: Sequence[int]) -> Tuple[Optional[str], bool]:
    """比特流 -> (文字, 是否通过同步头与 CRC 校验)。"""
    if len(bits) < HEADER_BITS or _bits_to_int(bits[:8]) != SYNC:
        return None, False
    length = _bits_to_int(bits[8:24])
    if length <= 0 or HEADER_BITS + 8 * length > len(bits):
        return None, False
    payload = bytearray()
    for i in range(length):
        s = 24 + 8 * i
        payload.append(_bits_to_int(bits[s:s + 8]))
    crc = _bits_to_int(bits[24 + 8 * length:HEADER_BITS + 8 * length])
    if _crc16(bytes(payload)) != crc:
        return None, False
    try:
        return bytes(payload).decode("utf-8"), True
    except UnicodeDecodeError:
        return None, False


# --------------------------------------------------------------------------- #
# 二、音频预处理、容量与冗余
# --------------------------------------------------------------------------- #
def to_mono_float(audio) -> np.ndarray:
    """统一成 float64 单声道：立体声混音、整型归一化、NaN 检查。"""
    arr = np.asarray(audio)
    if arr.ndim == 2:
        arr = arr.mean(axis=1 if arr.shape[0] > arr.shape[1] else 0)
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    if np.issubdtype(np.asarray(audio).dtype, np.integer):
        info = np.iinfo(np.asarray(audio).dtype)
        arr = arr / float(max(abs(info.min), info.max))
    if arr.size and not np.all(np.isfinite(arr)):
        raise ValueError("音频中存在 NaN/Inf，请检查输入文件。")
    return arr


def _resample(x: np.ndarray, sr_in: float, sr_out: int = FS_DEFAULT) -> np.ndarray:
    if x.size == 0 or abs(float(sr_in) - sr_out) < 1e-6:
        return x
    if resample_poly is not None:
        g = math.gcd(int(round(sr_in)), sr_out)
        return resample_poly(x, sr_out // g, int(round(sr_in)) // g)
    n_out = max(1, int(round(x.size * sr_out / float(sr_in))))
    return np.interp(np.linspace(0, x.size - 1, n_out), np.arange(x.size), x)


def capacity_bits(n_samples: int) -> int:
    """可承载的原始比特数：每段 4 bit（4 个载体份，每份 1 bit）。"""
    return BITS_PER_SEG * (n_samples // SEG_LEN)


def redundancy_for(n_samples: int) -> int:
    """冗余次数只由容量决定，嵌入端/提取端用同一规则，无需额外传参。"""
    cap = capacity_bits(n_samples)
    return int(min(REDUNDANCY_MAX, max(1, cap // 200)))


def payload_capacity_bytes(n_samples: int) -> int:
    """扣除冗余与 40 bit 头部（8+16+16）后，能嵌入的字节数。"""
    usable = capacity_bits(n_samples) // redundancy_for(n_samples)
    return max(0, (usable - HEADER_BITS) // 8)


# --------------------------------------------------------------------------- #
# 三、SWT + DCT + 相对能量 QIM（单份系数）
# --------------------------------------------------------------------------- #
def _split_sections(a: np.ndarray) -> List[np.ndarray]:
    """把 3 级近似系数切成 8 份，除不尽时余数并入最后一份。"""
    ell = len(a) // N_SECTIONS
    secs = [a[i * ell:(i + 1) * ell] for i in range(N_SECTIONS - 1)]
    secs.append(a[(N_SECTIONS - 1) * ell:])
    return secs


def _section_energy(sec: np.ndarray) -> float:
    """一份系数的能量。"""
    return float(np.dot(sec, sec))


def _pair_ratio(e_a: float, e_ref: float) -> float:
    """相对能量 Q = Ea / (Ea + Eref)，对整体增益完全免疫。"""
    denom = e_a + e_ref
    return 0.5 if denom <= 1e-18 else e_a / denom


def _qim_target(q: float, bit: int, step: float) -> float:
    """量化到"下栅格 + 1/4 步长(bit=0) / + 3/4 步长(bit=1)"。"""
    grid = math.floor(q / step)
    return (grid + (0.75 if bit else 0.25)) * step


def _embed_segment(approx: np.ndarray, bits: Sequence[int], step: float) -> np.ndarray:
    """在一段的 4 个载体份上嵌入 4 bit。"""
    secs = _split_sections(approx)
    e = [_section_energy(s) for s in secs]
    ref = sum(e[i] for i in REFS) / len(REFS)
    if ref <= 1e-18:
        return approx
    for m, bit in enumerate(bits):
        q = _pair_ratio(e[m], ref)
        t = min(max(_qim_target(q, bit, step), 0.02), 0.98)
        target = t * ref / (1.0 - t)
        if e[m] <= 1e-18:
            continue
        secs[m] = secs[m] * math.sqrt(target / e[m])
    return np.concatenate(secs)


def _extract_segment(approx: np.ndarray, step: float) -> Tuple[np.ndarray, np.ndarray]:
    """返回该段 4 个比特的软判决（>0 判 1）与对应的 Q 值。"""
    secs = _split_sections(approx)
    e = [_section_energy(s) for s in secs]
    ref = sum(e[i] for i in REFS) / len(REFS)
    soft, ratios = [], []
    for m in CARRIERS:
        q = _pair_ratio(e[m], ref)
        ratios.append(q)
        soft.append((q - math.floor(q / step) * step) - step / 2.0)
    return np.asarray(soft), np.asarray(ratios)


# --------------------------------------------------------------------------- #
# 四、段级编解码
# --------------------------------------------------------------------------- #
def _segment_approx(seg: np.ndarray) -> np.ndarray:
    """3 级 SWT 的近似系数（与段等长，平移不变）。"""
    coeffs = pywt.swt(seg, WAVELET, level=LEVEL)
    return coeffs[0][0]


def _segment_from_approx(seg: np.ndarray, approx: np.ndarray) -> np.ndarray:
    """把修改后的近似系数写回，逆 SWT 得到该段时域信号。"""
    coeffs = [list(pair) for pair in pywt.swt(seg, WAVELET, level=LEVEL)]
    coeffs[0][0] = approx
    return pywt.iswt([tuple(p) for p in coeffs], WAVELET)


def _silence_threshold(approx_list: List[np.ndarray]) -> Tuple[float, float]:
    """返回 (静音阈值, 中位段范数)。"""
    norms = [float(np.linalg.norm(a)) for a in approx_list]
    pos = [n for n in norms if n > 0]
    med = float(np.median(pos)) if pos else 0.0
    return max(med * SILENCE_RATIO, 1e-9), med


# --------------------------------------------------------------------------- #
# 五、报告结构体
# --------------------------------------------------------------------------- #
@dataclass
class EmbedReport:
    n_samples: int
    duration_s: float
    sr: int
    n_segments: int
    capacity_bits: int
    redundancy: int
    payload_bits: int
    payload_bytes: int
    snr_db: float
    step: float
    silent_sections: int

    def as_dict(self) -> Dict[str, Union[int, float]]:
        return self.__dict__.copy()


@dataclass
class ExtractReport:
    text: str = ""
    valid: bool = False
    sync_ok: bool = False
    crc_ok: bool = False
    payload_bits: int = 0
    raw_ber: float = 0.0
    offset_used: int = 0
    erased_ratio: float = 0.0
    note: str = ""
    diagnostics: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        return self.__dict__.copy()


# --------------------------------------------------------------------------- #
# 六、主接口
# --------------------------------------------------------------------------- #
def embed(original_audio: Union[np.ndarray, str],
          sr: int,
          text: str,
          step: float = STEP,
          return_report: bool = False):
    """把文字水印嵌入音频。"""
    if isinstance(original_audio, str):
        import soundfile as sf
        original_audio, sr = sf.read(original_audio, always_2d=False)

    x = to_mono_float(original_audio)
    if x.size == 0:
        raise ValueError("输入音频为空。")
    x = _resample(x, sr, FS_DEFAULT)

    n_seg = x.size // SEG_LEN
    cap = capacity_bits(x.size)
    msg = text_to_bits(text)
    redundancy = redundancy_for(x.size)
    usable = cap // redundancy

    if n_seg < 4:
        raise ValueError(
            f"音频过短：仅 {x.size} 个采样点（{x.size / FS_DEFAULT:.2f} s），"
            f"至少需要 {4 * SEG_LEN} 点（约 {4 * SEG_LEN / FS_DEFAULT:.2f} s）。")
    if len(msg) > usable:
        raise ValueError(
            f"音频太短，装不下这段文字：容量 {cap} bit，冗余 ×{redundancy} 后可用 {usable} bit，"
            f"最多可嵌入 {payload_capacity_bytes(x.size)} 字节"
            f"（约 {payload_capacity_bytes(x.size)} 个英文/数字字符 或 "
            f"{payload_capacity_bytes(x.size) // 3} 个汉字）；当前文字需 {len(msg)} bit。"
            f"请加长音频或缩短水印文字。")

    stream = (msg * redundancy)
    stream = stream + [0] * (cap - len(stream))

    approx_list = [_segment_approx(x[i * SEG_LEN:(i + 1) * SEG_LEN]) for i in range(n_seg)]
    thresh, _ = _silence_threshold(approx_list)

    y = x.copy()
    silent = 0
    for i in range(n_seg):
        approx = approx_list[i].copy()
        if float(np.linalg.norm(approx)) < thresh:
            silent += BITS_PER_SEG
            continue
        mod = _embed_segment(approx, stream[BITS_PER_SEG * i: BITS_PER_SEG * i + BITS_PER_SEG], step)
        seg = x[i * SEG_LEN:(i + 1) * SEG_LEN]
        y[i * SEG_LEN:(i + 1) * SEG_LEN] = _segment_from_approx(seg, mod)

    y = np.clip(y, -1.0, 1.0)
    rep = EmbedReport(n_samples=x.size, duration_s=x.size / FS_DEFAULT, sr=FS_DEFAULT,
                      n_segments=n_seg, capacity_bits=cap, redundancy=redundancy,
                      payload_bits=len(msg), payload_bytes=len(text.encode("utf-8")),
                      snr_db=snr_db(x, y), step=step, silent_sections=silent)
    return (y, rep) if return_report else y


def _soft_bits(x: np.ndarray, step: float, offset: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """按段解出软判决与"是否有效（非静音）"标记。"""
    if offset:
        x = x[offset:] if offset > 0 else x[:offset]
    n_seg = x.size // SEG_LEN
    approx_list = [_segment_approx(x[i * SEG_LEN:(i + 1) * SEG_LEN]) for i in range(n_seg)]
    thresh, med = _silence_threshold(approx_list)
    soft, valid = [], []
    for approx in approx_list:
        norm = float(np.linalg.norm(approx))
        ok = norm >= thresh
        seg_soft, _ = _extract_segment(approx, step)
        for s in seg_soft:
            soft.append(s / step if ok else 0.0)
            valid.append(ok)
    return np.asarray(soft), np.asarray(valid)


def _vote(soft: np.ndarray, valid: np.ndarray, n: int, redundancy: int) -> Tuple[List[int], float]:
    """跨 R 次重复做软判决融合，静音份按擦除剔除。"""
    scores = np.zeros(n, dtype=np.float64)
    erased, total = 0, 0
    for i in range(n):
        for k in range(redundancy):
            j = i + k * n
            if j >= len(soft):
                continue
            total += 1
            if valid[j]:
                scores[i] += soft[j]
            else:
                erased += 1
    return [1 if s > 0 else 0 for s in scores], (erased / total if total else 0.0)


def _alignment_score(x: np.ndarray, offset: int, step: float, n_use: int = 8) -> float:
    """同步对齐质量：帧对齐正确时，残差应聚集在 Δ/4 与 3Δ/4 附近。"""
    seg_all = x[offset:] if offset >= 0 else x[:offset]
    total_seg = seg_all.size // SEG_LEN
    if total_seg < 4:
        return -1.0
    idx = np.linspace(int(total_seg * 0.2), int(total_seg * 0.8), n_use).astype(int)
    hits, total = 0, 0
    for i in idx:
        approx = _segment_approx(seg_all[i * SEG_LEN:(i + 1) * SEG_LEN])
        if float(np.linalg.norm(approx)) <= 1e-9:
            continue
        _, ratios = _extract_segment(approx, step)
        for q in ratios:
            resid = (q % step) / step
            total += 1
            if min(abs(resid - 0.25), abs(resid - 0.75)) < 0.15:
                hits += 1
    return hits / total if total else -1.0


def _vote_scores(soft: np.ndarray, valid: np.ndarray, n: int, redundancy: int) -> Tuple[np.ndarray, float]:
    """软判决按冗余副本累加，得到每个比特的置信度分数（>0 判 1）。"""
    scores = np.zeros(n, dtype=np.float64)
    erased, total = 0, 0
    for i in range(n):
        for k in range(redundancy):
            j = i + k * n
            if j >= len(soft):
                continue
            total += 1
            if valid[j]:
                scores[i] += soft[j]
            else:
                erased += 1
    return scores, (erased / total if total else 0.0)


def _chase_decode(scores: np.ndarray, n_flip: int = 4, pool: int = 10) -> Optional[str]:
    """Chase 式软判决纠错。"""
    base = [1 if s > 0 else 0 for s in scores]
    text, ok = bits_to_text(base)
    if ok:
        return text
    order = np.argsort(np.abs(scores))[:pool]
    cands = [()]
    for r in range(1, n_flip + 1):
        from itertools import combinations
        cands += list(combinations(range(len(order)), r))
    for combo in cands:
        if not combo:
            continue
        bits = base[:]
        for c in combo:
            bits[order[c]] ^= 1
        text, ok = bits_to_text(bits)
        if ok:
            return text
    return None


def _try_decode(soft: np.ndarray, valid: np.ndarray, redundancy: int,
                max_bytes: int) -> Optional[Tuple[str, int, float, float]]:
    """逐个候选长度试解，靠同步头 + CRC-16 校验确认真伪。"""
    for length in range(max_bytes, 0, -1):
        n = HEADER_BITS + 8 * length
        if n * redundancy > len(soft):
            continue
        scores, erased_ratio = _vote_scores(soft, valid, n, redundancy)
        if bits_to_text([1 if s > 0 else 0 for s in scores])[1]:
            text, _ = bits_to_text([1 if s > 0 else 0 for s in scores])
            hard = (soft > 0).astype(int)
            rep = np.tile([1 if s > 0 else 0 for s in scores], redundancy)[: n * redundancy]
            ber = float(np.mean(hard[:len(rep)] != rep)) * 100.0
            return text, n, ber, erased_ratio
        sync_match = sum(1 for a, b in zip([1 if s > 0 else 0 for s in scores[:8]],
                                           _int_to_bits(SYNC, 8)) if a == b)
        if sync_match >= 7:
            text = _chase_decode(scores)
            if text:
                hard = (soft > 0).astype(int)
                rep = np.tile([1 if s > 0 else 0 for s in scores], redundancy)[: n * redundancy]
                ber = float(np.mean(hard[:len(rep)] != rep)) * 100.0
                return text, n, ber, erased_ratio
    return None


def _sync_search(x: np.ndarray, step: float, max_offset: int,
                 n_trial: int = 12) -> Tuple[Dict[int, float], List[int]]:
    """在 ±max_offset 内搜索帧对齐偏移量（三级策略：粗搜、精搜、一致性排序）。"""
    scores: Dict[int, float] = {0: _alignment_score(x, 0, step, 12)}
    if max_offset <= 0 or x.size <= 40 * SEG_LEN:
        return scores, [0]

    step_c = 16
    grid = list(range(0, max_offset + 1, step_c))
    coarse = {o: _alignment_score(x, o, step, 4) for o in grid}
    top = sorted(((v, abs(o), o) for o, v in coarse.items() if v >= 0),
                 key=lambda t: (-t[0], t[1]))[:6]

    centers = {0}
    for _, _, o in top:
        centers.add(o)

    radius = step_c
    for c in list(centers):
        for d in range(-radius, radius + 1):
            o = c + d
            if 0 < abs(o) < x.size - 40 * SEG_LEN:
                scores[o] = _alignment_score(x, o, step, 12)

    def consistency(off: int) -> float:
        soft, valid = _soft_bits(x, step, off)
        redundancy = redundancy_for(x.size)
        n = min(len(soft) // max(1, redundancy), 512)
        if n <= 0:
            return 0.0
        sc, _ = _vote_scores(soft, valid, n, redundancy)
        num = den = 0.0
        for i in range(n):
            copies = [soft[i + k * n] for k in range(redundancy)
                      if i + k * n < len(soft) and valid[i + k * n]]
            if not copies:
                continue
            num += abs(float(np.sum(copies)))
            den += float(np.sum(np.abs(copies)))
        return num / den if den > 1e-12 else 0.0

    order = sorted(scores.items(), key=lambda kv: (-kv[1], abs(kv[0])))
    best_align = order[0][1] if order else 0.0
    short = [o for o, v in order if o != 0 and v >= 0.8 * best_align][:n_trial]
    finalists = [0] + short
    cons = {o: consistency(o) for o in finalists}
    finalists.sort(key=lambda o: (-cons[o], abs(o)))
    return {o: cons[o] for o in finalists}, finalists


def extract(attacked_audio: Union[np.ndarray, str],
            sr: int,
            step: float = STEP,
            max_offset: int = 2048,
            details: bool = False):
    """从（可能被攻击的）音频中盲提取文字水印。"""
    if isinstance(attacked_audio, str):
        import soundfile as sf
        attacked_audio, sr = sf.read(attacked_audio, always_2d=False)
    x = to_mono_float(attacked_audio)
    if x.size < 4 * SEG_LEN:
        raise ValueError("音频过短，无法进行水印提取（至少约 0.2 s）。")
    x = _resample(x, sr, FS_DEFAULT)

    redundancy = redundancy_for(x.size)
    max_bytes = max(1, min(4096, (capacity_bits(x.size) // redundancy - HEADER_BITS) // 8))

    scores, trials = _sync_search(x, step, max_offset)

    best: Optional[ExtractReport] = None
    for off in trials:
        soft, valid = _soft_bits(x, step, off)
        res = _try_decode(soft, valid, redundancy, max_bytes)
        if res:
            text, n, ber, erased = res
            best = ExtractReport(text=text, valid=True, sync_ok=True, crc_ok=True,
                                 payload_bits=n, raw_ber=ber, offset_used=off,
                                 erased_ratio=erased,
                                 note=f"校验通过（冗余 ×{redundancy}，时延补偿 {off} 点，"
                                      f"对齐度 {scores.get(off, 0.0):.2f}）",
                                 diagnostics={"alignment": float(scores.get(off, 0.0))})
            break
    if best is not None:
        return best if details else best.text

    soft, valid = _soft_bits(x, step, 0)
    rep = ExtractReport(note="未通过 CRC 校验：音频可能被严重压缩/重采样/裁剪，水印已被破坏",
                        erased_ratio=float(1 - valid.mean()) if len(valid) else 1.0)
    n = min(max_bytes, 16) * 8 + HEADER_BITS
    if len(soft) >= n:
        voted, erased = _vote(soft, valid, n, redundancy)
        text, ok = bits_to_text(voted)
        rep.text = text or ""
        rep.sync_ok = ok
        rep.payload_bits = n
        rep.erased_ratio = erased
    return rep if details else rep.text


# --------------------------------------------------------------------------- #
# 七、评价指标
# --------------------------------------------------------------------------- #
def snr_db(original: np.ndarray, watermarked: np.ndarray) -> float:
    n = min(original.size, watermarked.size)
    a, b = original[:n], watermarked[:n]
    noise = float(np.sum((a - b) ** 2))
    if noise <= 1e-20:
        return float("inf")
    return float(10.0 * np.log10(float(np.sum(a * a)) / noise))


def ber(original_text: str, extracted_text: str) -> float:
    """把两段文字还原为比特流后逐位比较（%）。"""
    if not extracted_text:
        return 100.0
    try:
        b1, b2 = text_to_bits(original_text), text_to_bits(extracted_text)
    except ValueError:
        return 100.0
    if len(b1) != len(b2):
        return 100.0
    return 100.0 * sum(int(p != q) for p, q in zip(b1, b2)) / len(b1)


# --------------------------------------------------------------------------- #
# 八、文件级便捷接口
# --------------------------------------------------------------------------- #
def embed_file(wav_path: str, text: str, out_path: str,
               step: float = STEP) -> EmbedReport:
    import soundfile as sf
    data, sr = sf.read(wav_path, always_2d=False)
    y, rep = embed(data, sr, text, step=step, return_report=True)
    sf.write(out_path, y.astype(np.float32), FS_DEFAULT, subtype="PCM_16")
    return rep


def extract_file(wav_path: str, step: float = STEP, details: bool = False,
                 max_offset: int = 2048):
    import soundfile as sf
    data, sr = sf.read(wav_path, always_2d=False)
    return extract(data, sr, step=step, details=details, max_offset=max_offset)


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/speech_female.wav"
    msg = sys.argv[2] if len(sys.argv) > 2 else "Hello_BIT"
    info = embed_file(path, msg, "results/_selftest.wav")
    print(f"[嵌入] 段数={info.n_segments} 时长={info.duration_s:.2f}s 容量={info.capacity_bits}bit "
          f"冗余×{info.redundancy} SNR={info.snr_db:.2f}dB 静音份数={info.silent_sections}")
    rep = extract_file("results/_selftest.wav", details=True)
    print(f"[提取] text={rep.text!r} valid={rep.valid} BER={rep.raw_ber:.2f}% 偏移={rep.offset_used}")