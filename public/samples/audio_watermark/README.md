# audio_watermark 样例

- 输入：`data/male_speech.wav`
- 水印：`Hello_BIT`
- 参数：`step=0.08`
- 输出：`watermarked.wav`
- 观察重点：SNR 约 26.73 dB，回读校验通过，提取 `Hello_BIT` 且 CRC-16 通过。
- 实验汇总：`results/summary.md`
- 波形图：`figures/fig_waveform.png`
- 频谱图：`figures/fig_spectrum.png`
- 成功率柱状图：`figures/fig_success_bar.png`
- 误码率折线图：`figures/fig_ber_curves.png`
