# 鲁棒音频水印嵌入与提取系统（Robust Audio Watermarking）

北京理工大学《语音识别与合成》课程大作业：复现论文  
M. Yamni, H. Karmouni, M. Sayyouri, H. Qjidaa,  
*Robust audio watermarking scheme based on fractional Charlier moment transform and dual tree complex wavelet transform*,  
Expert Systems with Applications 203 (2022) 117325.

---

## 1. 项目简介

本项目实现了一个基于变换域的鲁棒音频水印系统，支持：

- 将文字水印 `Hello_BIT` 盲嵌入 44.1 kHz 单声道音频；
- 在无原始音频辅助的情况下盲提取文字水印；
- 提供 Streamlit 交互式 Web 前端；
- 包含 31 项攻击模拟与自动化评估脚本。

### 复现策略与工程映射

原论文使用 3 级 DTCWT + FrCMT + 相对能量量化。本项目做如下等效工程映射：

| 论文方法 | 本工程实现 | 说明 |
| --- | --- | --- |
| DTCWT（3级） | **SWT**（平稳/非抽取小波变换，3级，db4） | 保持平移不变且 PyWavelets 可直接可逆实现 |
| FrCMT | **DCT** | 正交变换，起能量集中与可逆作用 |
| 相对能量量化 | **SWT + DCT 相对能量量化**（8份：前4份载体，后4份参考能量） | 对整体增益免疫，嵌入即精确 |
| 提取同步 | **8bit 同步头 + 16bit 长度 + CRC-16 + 三级同步搜索** | 抵抗 MP3 编解码等固定时延与平移攻击 |

核心参数：`FS=44100`、`SEG_LEN=2048`、`N_SECTIONS=8`、`WAVELET=db4`、`LEVEL=3`、`STEP=0.08`、`REDUNDANCY_MAX=5`。

---

## 2. 目录结构

```text
AudioWatermark_Final/
├── app.py                 # Streamlit 前端
├── watermark_core.py      # 核心水印算法（嵌入/提取/同步搜索）
├── attacks.py             # 31 项攻击模拟
├── evaluate.py            # 批量实验与图表生成
├── requirements.txt       # Python 依赖
├── data/                  # 测试音频（WAV）
├── results/
│   ├── results.csv        # 逐条实验数据
│   └── summary.md         # 攻击成功率汇总表
├── figures/
│   ├── fig_waveform.png
│   ├── fig_spectrum.png
│   ├── fig_success_bar.png
│   └── fig_ber_curves.png
└── README.md
```

---

## 3. 环境依赖

建议 Python 3.10+（Windows / Linux 均可）。

```bash
pip install -r requirements.txt
```

`requirements.txt`：

```text
numpy>=1.26
scipy>=1.11
PyWavelets>=1.5
soundfile>=0.12
lameenc>=1.6
matplotlib>=3.7
streamlit>=1.30
```

说明：本项目不依赖 ffmpeg，MP3 攻击使用 `lameenc` 编码 + `soundfile` 解码。

---

## 4. 运行方式

### 4.1 启动 Web 前端

```bash
python -m streamlit run app.py
```

浏览器打开终端提示地址（如 `http://localhost:8501` 或 `8502`）。

操作流程：

1. 选择“嵌入水印”模式，上传 `data/male_speech.wav`；
2. 输入文字水印 `Hello_BIT`，点击“开始嵌入水印”；
3. 查看 SNR、容量、冗余、静音份数及回读校验结果；
4. 下载 `watermarked.wav`；
5. 左侧切换“提取水印”，上传刚下载的 `watermarked.wav`，点击“开始提取”；
6. 成功恢复 `Hello_BIT`，显示 CRC-16 校验通过、时延补偿点数、擦除率。

### 4.2 运行批量评估

```bash
python evaluate.py
```

输出：

- `results/results.csv`
- `results/summary.md`
- `figures/fig_waveform.png`
- `figures/fig_spectrum.png`
- `figures/fig_success_bar.png`
- `figures/fig_ber_curves.png`

---

## 5. 实验结果摘要

- 测试样本：4 个 WAV 音频（男声、女声、长音频、纯音乐），44.1 kHz。
- 嵌入 SNR：26.73 ~ 27.44 dB，均大于 20 dB 不可感知性要求。
- 31 项攻击测试：
  - 100% 通过：AWGN 15/20/30 dB、重采样 8k/11k/22k Hz、重量化 8/24 bit、低通 4k/500 Hz、幅度×0.8/1.2、平移 5/10/50 点、MP3 128 kbps。
  - 部分通过：高通 200 Hz（50%）、回声 50ms（75%）、平移 150 点（75%）、MP3 112k（75%）、64k（50%）。
  - 失效：裁剪 10~30%、强回声 300ms/40%、MP3 32k、微信式二次压缩。
- 真实场景失效分析：微信式二次压缩成功率为 0%；控制变量实验显示 MP3 32k 加时延补偿后成功率由 0% 回升至 50%，说明帧同步失配是失效主因之一。

完整数据见 `results/summary.md` 与 `figures/`。

---

## 6. 华为云部署

- 公网访问地址：`http://123.249.8.47:8501`
- 部署环境：
  - 华为云 ECS，Huawei Cloud EulerOS 3
  - Python 3.11.6
  - 服务端口：8501
  - 后台服务名称：`watermark`，已配置开机自启
- 已验证流程：
  1. 上传 `demo_5s.wav`；
  2. 输入水印 `Hello_BIT`；
  3. 嵌入成功，回读校验通过；
  4. 下载 `watermarked.wav`；
  5. 上传 `watermarked.wav` 提取，成功得到 `Hello_BIT`，CRC-16 校验通过。

---

## 7. 仓库与网盘链接

- GitHub 仓库：`https://github.com/Aurora-421/AudioWatermark_Final`
- 百度网盘：通过网盘分享的文件：语音识别与合成大作业
链接: https://pan.baidu.com/s/12v9Z1QB9-BW2q2GPSQbAVA 提取码: pnv5

---

## 8. 说明

- 演示水印统一使用 `Hello_BIT`。
- 如遇缺少依赖或音频过短提示，请按界面报错调整音频长度或水印文字长度。