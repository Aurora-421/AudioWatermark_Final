# -*- coding: utf-8 -*-
"""
Streamlit 前端
运行：  streamlit run app.py
"""
import io
import time

import numpy as np
import soundfile as sf
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import watermark_core as wc

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(page_title="鲁棒音频水印嵌入与提取系统", page_icon="🎵", layout="wide")


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def wave_fig(y: np.ndarray, sr: int, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 2.4))
    t = np.arange(len(y)) / sr
    ax.plot(t, y, color="#2f7ed8", lw=0.5)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("幅度")
    ax.grid(ls="--", alpha=0.3)
    fig.tight_layout()
    return fig


def read_upload(uploaded) -> tuple[np.ndarray, int]:
    data, sr = sf.read(io.BytesIO(uploaded.getvalue()), always_2d=False)
    return wc.to_mono_float(data), sr


def wav_bytes(y: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(y, -1, 1).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# 侧边栏
# --------------------------------------------------------------------------- #
st.sidebar.title("🎛️ 功能选择")
mode = st.sidebar.radio("选择操作模式", ["嵌入水印", "提取水印"])
st.sidebar.markdown("---")
st.sidebar.caption(
    "算法：3 级 SWT（平移不变小波）+ DCT + 相对能量量化（复现 DTCWT-FrCMT 方案，"
    "DTCWT→SWT、FrCMT→DCT 的替代说明见 README）"
)

st.title("🎵 鲁棒音频水印嵌入与提取系统")
st.caption("基于 DTCWT + SVD 的音频内容保护方案（北京理工大学）")

# --------------------------------------------------------------------------- #
# 嵌入水印
# --------------------------------------------------------------------------- #
if mode == "嵌入水印":
    st.header("🔒 嵌入水印")
    up = st.file_uploader("上传音频文件（WAV 格式）", type=["wav", "flac", "mp3"])
    text = st.text_input("输入要嵌入的文字水印", value="Hello_BIT")
    go = st.button("🚀 开始嵌入水印", type="primary")

    if up is not None:
        x, sr = read_upload(up)
        st.info(f"原始音频信息：采样率 {sr} Hz，长度 {len(x) / sr:.2f} 秒，"
                f"可承载约 {wc.payload_capacity_bytes(int(len(x) * wc.FS_DEFAULT / sr))} 字节水印")
        st.pyplot(wave_fig(x, sr, "原始音频波形"))

    if go:
        if up is None:
            st.error("请先上传音频文件。")
            st.stop()
        if not text.strip():
            st.error("水印文字不能为空。")
            st.stop()
        with st.spinner("正在进行小波分解与时频域量化嵌入，请稍候..."):
            t0 = time.time()
            try:
                y, rep = wc.embed(x, sr, text, return_report=True)
            except ValueError as e:          # 数据校验失败：给出可读提示，不让页面崩
                st.error(str(e))
                st.stop()
            cost = time.time() - t0
        st.success(f"嵌入完成，用时 {cost:.2f} 秒")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("SNR", f"{rep.snr_db:.2f} dB")
        c2.metric("容量", f"{rep.capacity_bits} bit")
        c3.metric("冗余", f"×{rep.redundancy}")
        c4.metric("静音份数", f"{rep.silent_sections}")
        st.pyplot(wave_fig(y, wc.FS_DEFAULT, "带水印音频波形（与原始波形几乎重合）"))

        # 立即回读校验：嵌入后马上盲提取一次，确认流程闭环
        check = wc.extract(y, wc.FS_DEFAULT, details=True)
        if check.valid:
            st.success(f"回读校验通过：提取到「{check.text}」")
        else:
            st.warning("回读校验未通过（音频过短或能量过低），请换一段更长的音频试试。")

        st.download_button("📥 下载带水印的音频（WAV）", wav_bytes(y, wc.FS_DEFAULT),
                           file_name="watermarked.wav", mime="audio/wav")

# --------------------------------------------------------------------------- #
# 提取水印
# --------------------------------------------------------------------------- #
else:
    st.header("🔓 提取水印")
    up = st.file_uploader("上传带水印的音频文件", type=["wav", "flac", "mp3"])
    go = st.button("🔍 开始提取", type="primary")

    if go:
        if up is None:
            st.error("请先上传音频文件。")
            st.stop()
        z, sr = read_upload(up)
        with st.spinner("正在做同步搜索与盲提取，请稍候..."):
            t0 = time.time()
            rep = wc.extract(z, sr, details=True)
            cost = time.time() - t0
        st.success(f"提取完成，用时 {cost:.2f} 秒")
        st.markdown("##### 提取结果")
        if rep.valid:
            st.text_area("提取到的水印", rep.text, height=110)
            st.caption(f"CRC-16 校验通过；时延补偿 {rep.offset_used} 点；"
                       f"擦除率 {rep.erased_ratio * 100:.1f}%")
        else:
            st.text_area("提取到的水印", rep.text or "（未能通过校验）", height=110)
            st.warning(rep.note or "未通过校验：音频可能被严重压缩/裁剪，水印已被破坏。")
        st.pyplot(wave_fig(z, sr, "上传音频波形"))