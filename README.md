# 基于 SWT+DCT 相对能量量化的鲁棒音频水印系统复现

## 1. 小组与项目

| 选题名称 | 基于 SWT+DCT 相对能量量化的鲁棒音频水印系统复现 |
| 成员 | 冯一萱（GitHub: Aurora-421）、张译月；分工：冯一萱负责前端系统、实验评估、报告统稿与材料整理；张译月负责核心算法复现、同步与纠错模块及云端部署 |
| 方法 ID | audio_watermark |
| 本组仓库与提交分支 | https://github.com/Aurora-421/AudioWatermark_Final ，分支 main |

本组方法面向音频版权保护，将文字水印（如 `Hello_BIT`）盲嵌入 44.1kHz 单声道音频，并在压缩、加噪、重采样、裁剪等攻击后盲提取。适用于 WAV/FLAC/MP3 音频素材，目标是在 SNR > 20 dB 不可感知前提下，实现多种攻击下的稳定提取。

## 2. 论文与代码来源

- 论文名称、作者、年份与链接：M. Yamni, H. Karmouni, M. Sayyouri, H. Qjidaa, *Robust audio watermarking scheme based on fractional Charlier moment transform and dual tree complex wavelet transform*, Expert Systems with Applications 203 (2022) 117325.
- 使用的 baseline/开源项目及版本或提交链接：无，按论文方法自行工程复现。
- 本组算法代码位置或源码仓库及版本链接：本仓库 `watermark_core.py`、`attacks.py`、`evaluate.py`、`app.py`；源码仓库 https://github.com/Aurora-421/AudioWatermark_Final
- 第三方许可证与引用说明：使用 numpy、scipy、PyWavelets、soundfile、lameenc、matplotlib、streamlit，遵循各自开源许可证。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 文字水印嵌入/盲提取 | 已完成 | `watermark_core.py` 的 `embed` / `extract` |
| SWT+DCT+相对能量 QIM | 已完成 | `watermark_core.py` |
| 31 项攻击模拟 | 已完成 | `attacks.py` |
| 批量评估与图表 | 已完成 | `evaluate.py`，输出 `results/`、`figures/` |
| Streamlit 前端 | 已完成 | `app.py`，本地运行 `python -m streamlit run app.py` |
| 华为云部署 | 已完成 | http://123.249.8.47:8501 |

## 4. 输入、输出与参数

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| input_file | WAV/FLAC/MP3 音频 | 是 | 44.1kHz 单声道，建议 ≥ 0.2s，5s 可承载约 21 字节水印 |
| watermark_text | 字符串 | 是 | 如 `Hello_BIT` |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| step | float | 0.08 | 相对能量 QIM 量化步长 |
| max_offset | int | 2048 | 提取同步搜索时延上限 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| watermarked_audio | WAV | 带水印音频 |
| extracted_text | 字符串/JSON | 提取出的文字水印及 CRC 校验状态 |

## 5. 环境与安装

- 已验证的操作系统：Windows 11 / Linux 均可
- Python：3.10+
- 主要依赖：numpy>=1.26、scipy>=1.11、PyWavelets>=1.5、soundfile>=0.12、lameenc>=1.6、matplotlib>=3.7、streamlit>=1.30
- CPU/GPU：无需 GPU，CPU 即可；内存建议 ≥ 2GB
- 依赖文件位置：`requirements.txt`
- 权重下载来源：无（无需模型权重）
- 安装命令：

```bash
pip install -r requirements.txt
```

## 6. 启动与运行

### 6.1 启动前端

```bash
python -m streamlit run app.py
```

预期：浏览器打开本地地址（如 `http://localhost:8501` 或 `8502`）。

### 6.2 运行批量评估

```bash
python evaluate.py
```

预期输出：

- `results/results.csv`
- `results/summary.md`
- `figures/fig_waveform.png`
- `figures/fig_spectrum.png`
- `figures/fig_success_bar.png`
- `figures/fig_ber_curves.png`

### 6.3 在线接口

- 华为云访问地址：`http://123.249.8.47:8501`
- 已验证：上传音频 → 输入 `Hello_BIT` → 嵌入成功回读校验 → 下载 → 提取成功且 CRC-16 通过。

### 6.4 首次运行示例

1. 选择“嵌入水印”模式；
2. 上传 `data/male_speech.wav`；
3. 输入 `Hello_BIT`；
4. 点击“开始嵌入水印”，得到 SNR 约 26.73 dB、容量 428 bit、回读校验通过；
5. 下载 `watermarked.wav`；
6. 切换“提取水印”，上传 `watermarked.wav`，点击“开始提取”，应得到 `Hello_BIT` 且 CRC-16 通过。

### 6.5 算法配置文件

- 按平台要求位于 `public/methods/audio_watermark.json`（需在 Fork 仓库中补充）。

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| male_speech | `data/male_speech.wav` | `results/results.csv`、`figures/` | 水印 `Hello_BIT`，step=0.08 | SNR 26.73dB，提取成功；31 项攻击统计见 summary.md |

## 8. 验证与已知限制

- 实际执行测试：4 个样本、31 项攻击；AWGN、重采样、重量化、低通、幅度缩放、平移≤50点、MP3 128kbps 等 100% 通过。
- 部分通过：高通 200Hz 50%、回声 50ms 75%、平移 150 点 75%、MP3 112k 75%、64k 50%。
- 失效：裁剪 10~30%、强回声 300ms/40%、MP3 32k、微信式二次压缩。
- 接口状态：本地与华为云均已验证可用。
- 已知限制：未实现 FrCMT 分数阶密钥与混沌加密；极低码率压缩和裁剪仍会失效。
- 耗时：5 秒音频嵌入约 0.1 秒，提取约 1 秒。

## 9. 附加文档

- [课程项目说明 README](README.md)
- [实验汇总表](results/summary.md)
- [实验结果 CSV](results/results.csv)
- [波形图](figures/fig_waveform.png)
- [频谱图](figures/fig_spectrum.png)
- [成功率柱状图](figures/fig_success_bar.png)
- [误码率折线图](figures/fig_ber_curves.png)
