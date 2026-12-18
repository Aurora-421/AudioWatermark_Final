# -*- coding: utf-8 -*-
"""
实验评估脚本
================================================================
运行：  python evaluate.py            
产物：  results/results.csv          
        results/summary.md           
        figures/fig_*.png            
"""
from __future__ import annotations

import csv
import os
import time
from typing import Dict, List

import numpy as np
import soundfile as sf

import attacks as atk
import watermark_core as wc

MSG_BITS = wc.text_to_bits(wc.__dict__.get("__MSG__", "Hello_BIT"))

DATA_DIR = "data"
RESULT_DIR = "results"
FIG_DIR = "figures"
STEP = wc.STEP
MESSAGE = "Hello_BIT"

# 让 matplotlib 能显示中文（Windows 自带微软雅黑）
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def raw_bit_ber(z: np.ndarray, n_samples: int, offset: int = 0) -> float:
    """原始比特误码率：把解出的比特流（含冗余融合）与真实比特流逐位比较。

    即使 CRC 校验失败（文字解不出来），这个指标也能反映"退化程度"，
    因此比单纯的"成功/失败"更适合画 BER 曲线。
    """
    soft, valid = wc._soft_bits(z, STEP, offset)
    ref = wc.text_to_bits(MESSAGE)
    n = len(ref)
    redundancy = wc.redundancy_for(n_samples)
    if n * redundancy > len(soft):
        return 100.0
    scores, _ = wc._vote_scores(soft, valid, n, redundancy)
    hard = (scores > 0).astype(int)
    return float(100.0 * np.mean(hard != np.array(ref)))


def raw_bit_ber_synced(z: np.ndarray, n_samples: int) -> float:
    """带同步搜索的原始比特误码率（MP3 等有固有时延，必须先对齐再比较）。"""
    try:
        _, trials = wc._sync_search(z, STEP, 2048)
        off = trials[0] if trials else 0
    except Exception:
        off = 0
    return raw_bit_ber(z, n_samples, off)


def ber_for_curve(z: np.ndarray, sr: int, n_samples: int) -> float:
    """折线图用误码率：先按完整提取流程找对齐点，成功则用该点算逐位误码率，
    失败则退化为"同步搜索最优偏移下的误码率"，因此曲线随攻击强度单调退化。"""
    res = wc.extract(z, sr, step=STEP, details=True)
    if res.valid:
        return raw_bit_ber(z, n_samples, res.offset_used)
    return raw_bit_ber_synced(z, n_samples)


def load_samples() -> List[str]:
    files = sorted(f for f in os.listdir(DATA_DIR) if f.lower().endswith(".wav"))
    return [os.path.join(DATA_DIR, f) for f in files]


def run_once(path: str) -> List[Dict]:
    x, sr = sf.read(path, always_2d=False)
    x = wc.to_mono_float(x)

    t0 = time.time()
    y, rep = wc.embed(x, sr, MESSAGE, step=STEP, return_report=True)
    t_embed = time.time() - t0

    rows = []
    for group, name, func, is_base in atk.attack_list():
        z = func(y)
        t1 = time.time()
        res = wc.extract(z, sr, step=STEP, details=True)
        t_ext = time.time() - t1
        rows.append({
            "sample": os.path.basename(path),
            "duration_s": round(rep.duration_s, 2),
            "snr_embed_db": round(rep.snr_db, 2),
            "capacity_bit": rep.capacity_bits,
            "payload_bit": rep.payload_bits,
            "redundancy": rep.redundancy,
            "embed_time_s": round(t_embed, 2),
            "extract_time_s": round(t_ext, 2),
            "group": group,
            "attack": name,
            "is_baseline": int(is_base),
            "success": int(res.valid),
            "success_text": res.text,
            "ber_percent": round(wc.ber(MESSAGE, res.text) if res.valid else 100.0, 2),
            "raw_bit_ber_percent": round(raw_bit_ber(z, len(y), res.offset_used)
                                  if res.valid else raw_bit_ber_synced(z, len(y)), 2),
            "offset_used": res.offset_used,
            "erased_ratio": round(res.erased_ratio, 3),
            "extracted": res.text,
        })
    return rows


def write_csv(rows: List[Dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: List[Dict], path: str) -> None:
    """按攻击名聚合（跨样本平均），生成 Markdown 汇总表。"""
    order, data = [], {}
    for r in rows:
        key = (r["group"], r["attack"])
        if key not in data:
            data[key] = []
            order.append(key)
        data[key].append(r)

    lines = ["| 攻击分组 | 攻击方式 | 成功率 | 文本 BER (%) | 比特 BER (%) |",
             "| --- | --- | --- | --- | --- |"]
    for key in order:
        rs = data[key]
        succ = np.mean([r["success"] for r in rs]) * 100
        ber = np.mean([r["ber_percent"] for r in rs])
        bit_ber = np.mean([r["raw_bit_ber_percent"] for r in rs])
        lines.append(f"| {key[0]} | {key[1]} | {succ:.0f}% | {ber:.2f} | {bit_ber:.2f} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def fig_grouped_bar(rows: List[Dict], path: str) -> None:
    """按攻击分组画"成功率"柱状图（论文 Fig.9 风格）。"""
    groups: Dict[str, List[float]] = {}
    for r in rows:
        groups.setdefault(r["attack"], []).append(r["success"])
    names = list(groups.keys())
    vals = [100 * np.mean(v) for v in groups.values()]

    fig, ax = plt.subplots(figsize=(12, 5.2))
    colors = ["#2f7ed8" if v >= 99 else ("#f2a93b" if v >= 50 else "#d9534f") for v in vals]
    bars = ax.bar(range(len(names)), vals, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=38, ha="right", fontsize=9)
    ax.set_ylabel("提取成功率 (%)")
    ax.set_ylim(0, 115)
    ax.set_title("各攻击下文字水印提取成功率（多样本平均）", fontsize=13)
    ax.grid(axis="y", ls="--", alpha=0.35)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_bitrate_curve(samples: List[tuple], path: str) -> None:
    """MP3 码率 / AWGN 信噪比两条折线：多样本平均的"原始比特误码率"。"""
    bitrates = [256, 192, 128, 112, 96, 64, 48, 32]
    snrs = [40, 35, 30, 25, 20, 15, 10]

    ber_mp3, ber_awgn = [], []
    for br in bitrates:
        vals = [ber_for_curve(atk.mp3(y, br), sr, len(y)) for y, sr in samples]
        ber_mp3.append(float(np.mean(vals)))
    for s_ in snrs:
        vals = [ber_for_curve(atk.awgn(y, s_), sr, len(y)) for y, sr in samples]
        ber_awgn.append(float(np.mean(vals)))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(bitrates, ber_mp3, "o-", color="#2f7ed8")
    axes[0].invert_xaxis()
    axes[0].set_xlabel("MP3 码率 (kbps)")
    axes[0].set_ylabel("原始比特误码率 (%)")
    axes[0].set_title("MP3 压缩：误码率随码率变化（多样本平均）")
    axes[0].grid(ls="--", alpha=0.35)

    axes[1].plot(snrs, ber_awgn, "s-", color="#d9534f")
    axes[1].invert_xaxis()
    axes[1].set_xlabel("AWGN 信噪比 (dB)")
    axes[1].set_ylabel("原始比特误码率 (%)")
    axes[1].set_title("加性高斯噪声：误码率随信噪比变化（多样本平均）")
    axes[1].grid(ls="--", alpha=0.35)
    for ax in axes:
        ax.set_ylim(-2, 55)
        ax.axhline(0, color="gray", lw=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_waveform(x: np.ndarray, y: np.ndarray, sr: int, path: str) -> None:
    """原始 / 带水印波形与差值（证明听不出差别）。"""
    n = min(len(x), 8 * sr)
    t = np.arange(n) / sr
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.2), sharex=True)
    axes[0].plot(t, x[:n], color="#2f7ed8", lw=0.6)
    axes[0].set_title("原始音频波形")
    axes[1].plot(t, y[:n], color="#2f9e5f", lw=0.6)
    axes[1].set_title(f"带水印音频波形（SNR = {wc.snr_db(x, y):.2f} dB）")
    axes[2].plot(t, (y - x)[:n] * 1000, color="#d9534f", lw=0.6)
    axes[2].set_title("差值 (×1000)")
    axes[2].set_xlabel("时间 (s)")
    for ax in axes:
        ax.grid(ls="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_spectrum(x: np.ndarray, y: np.ndarray, sr: int, path: str) -> None:
    """频谱对比（同图叠加，不重叠）。"""
    n = min(len(x), 4 * sr)
    win = np.hanning(n)
    X = np.abs(np.fft.rfft(x[:n] * win))
    Y = np.abs(np.fft.rfft(y[:n] * win))
    f = np.fft.rfftfreq(n, 1 / sr)
    mask = f <= 8000
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.semilogy(f[mask], X[mask] + 1e-9, label="原始", color="#2f7ed8", lw=0.9)
    ax.semilogy(f[mask], Y[mask] + 1e-9, label="带水印", color="#d9534f", lw=0.9, ls="--")
    ax.set_xlabel("频率 (Hz)")
    ax.set_ylabel("幅度")
    ax.set_title("频谱对比（0–8 kHz）")
    ax.legend(loc="upper right")
    ax.grid(ls="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    samples = load_samples()
    if not samples:
        raise SystemExit("data/ 目录下没有 wav 文件")

    all_rows: List[Dict] = []
    for path in samples:
        print(f"[评估] {os.path.basename(path)} ...")
        rows = run_once(path)
        all_rows.extend(rows)
        ok = sum(r["success"] for r in rows)
        print(f"        完成：{ok}/{len(rows)} 项攻击后仍可正确提取")

    write_csv(all_rows, os.path.join(RESULT_DIR, "results.csv"))
    summarize(all_rows, os.path.join(RESULT_DIR, "summary.md"))

    # 图表：用第一个样本生成示例波形/频谱/折线
    x, sr = sf.read(samples[0], always_2d=False)
    x = wc.to_mono_float(x)
    y = wc.embed(x, sr, MESSAGE, step=STEP)
    pairs = []
    for p in samples:
        xi, sri = sf.read(p, always_2d=False)
        xi = wc.to_mono_float(xi)
        pairs.append((wc.embed(xi, sri, MESSAGE, step=STEP), sri))
    fig_waveform(x, y, sr, os.path.join(FIG_DIR, "fig_waveform.png"))
    fig_spectrum(x, y, sr, os.path.join(FIG_DIR, "fig_spectrum.png"))
    fig_grouped_bar(all_rows, os.path.join(FIG_DIR, "fig_success_bar.png"))
    fig_bitrate_curve(pairs, os.path.join(FIG_DIR, "fig_ber_curves.png"))
    print("已输出 results/results.csv、results/summary.md 与 figures/*.png")
    with open(os.path.join(RESULT_DIR, "summary.md"), encoding="utf-8") as f:
        print(f.read())


if __name__ == "__main__":
    main()