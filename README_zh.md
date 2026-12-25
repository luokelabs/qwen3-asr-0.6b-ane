# 在苹果神经引擎上运行 Qwen3-ASR-0.6B

这里是制作脚本：把 **Qwen3-ASR-0.6B** 做成 643 MB 的 Core AI 模型，编码器和解码器都跑在 Mac 或 iPhone 的**神经引擎（ANE）**上。另附一个
Python 小程序，可以直接试用。

[English](README.md) · 模型：[Hugging Face](https://huggingface.co/luokelabs/Qwen3-ASR-0.6B-CoreAI-ANE) ·
1.7B 版：[qwen3-asr-ane](https://github.com/luokelabs/qwen3-asr-ane) · 详细数据和没走通的路：[docs/results.md](docs/results.md)

> 螺壳实验室的研究发布，不承诺支持和更新。

| | INT8 参考版（1.1 GB） | **本模型（643 MB）** |
|---|---:|---:|
| 中文 1500 条 | 92.60% | **92.51%** |
| 中文和中英混说 300 条 | 94.91% | **94.63%** |
| 7 种外语 525 条 | 92.76% | **92.19%** |

iPhone 17 Pro Max：App 内存峰值 609 MiB，不用 GPU；首次加载约 60 秒，之后 0.06 秒。

## ANE 和 GPU 对比

| 中位数 | iPhone 17 Pro Max：**ANE** | GPU 8 位 | GPU 混合位数 | Mac mini M6：**ANE** | GPU 8 位 | GPU 混合位数 |
|---|---:|---:|---:|---:|---:|---:|
| 流式转写，说完到定稿 | **59 ms** | 115 ms | 141 ms | **38 ms** | 52 ms | 53 ms |
| 流式转写，每条耗电（6.3 秒） | **4.7 J** | 8.1 J | 6.9 J | **6.9 J** | 11.3 J | 10.8 J |
| 整条转写，300 条 | 213 ms | 234 ms | **202 ms** | 136 ms | 94 ms | **75 ms** |
| 整条转写，每条耗电（6.3 秒） | 2.0 J | 2.1 J | **1.9 J** | 3.2 J | 3.0 J | **2.8 J** |
| 内存峰值 | **0.6 GB** | 1.3 GB | 1.0 GB | **0.7 GB** | 1.5 GB | 1.2 GB |

- **流式转写**（说话时约每秒重新转写一次，用上一次的文字当草稿）：ANE 更快，耗电少 32%–42%。
- **整条转写**：M6 上 GPU 明显更快，iPhone 上三者接近。ANE 版的短板是逐字解码，每出一个字都要算满 64 行。
- GPU 用的是 MLX Swift。“8 位”是 `mlx-community/Qwen3-ASR-0.6B-8bit`，300 条中文 94.93%，本模型 94.63%，差距在误差范围内。“混合位数”和本模型位宽相同，
  但没做 GPTQ，只为这次对比而做，没有发布；它只有 88.08%，主要是有一条录音陷入重复（去掉这条是 94.67%，同样去掉后 ANE 是 94.98%）。
- 耗电是整机功耗减去空闲功耗。iPhone 的数据来自电池读数，绝对值可能差 10%–20%，而且测试时手机在发热。ANE 的数据来自一个 Swift 测试程序，
  `transcribe.py` 的速度没有测。

每一步的用时和耗电见 [docs/results.md](docs/results.md#ane-against-gpu)。

## 试用

需要 Apple 芯片的 Mac、macOS 27、Xcode 27 命令行工具、Python 3.13。

```bash
scripts/setup.sh          # Python 环境和 ANEMLL Forge
scripts/download.sh       # 下载模型，645 MB
.venv/bin/python transcribe.py models/Qwen3-ASR-0.6B-CoreAI-ANE 录音.m4a --language auto
```

## 重新制作

```bash
scripts/setup.sh --bench && scripts/download.sh --src     # 另外下载考题、评分程序和 8 位源模型
data/fetch.sh                                             # 校准用的录音，几 GB
scripts/build.sh                                          # 生成 models/Qwen3-ASR-0.6B-CoreAI-ANE-build
.venv/bin/python eval/accuracy.py models/Qwen3-ASR-0.6B-CoreAI-ANE-build bench check foreign
```

| 步骤 | 脚本 | 做什么 |
|---|---|---|
| 1 | `data/` | 准备 Common Voice、ASCEND、FLEURS 录音；校准集、开发集和考题没有重复的句子 |
| 2 | `quant/encoder_gptq.py`、`export/encoder.py` | 编码器逐层 GPTQ：前 6 层 4 位，后 12 层 6 位，输出投影 8 位 |
| 3 | `quant/embed.py` | 词嵌入保留源模型的 8 位形式，展开后和 fp16 表逐位相同 |
| 4 | `quant/encoder_gptq.py k8`、`export/decoder.py` | 做一个 8 位参考模型，用它的转写给中文校准录音当答案 |
| 5 | `quant/decoder_calib.py`、`quant/decoder_gptq.py` | 用 646 条真实提示统计，其中三分之一带词典和自动语言；再做 4 位和 6 位 GPTQ |
| 6 | `export/decoder.py` | 导出 4 块（每块 7 层）加输出层；`k_proj` 8 位，`down_proj` 6 位，其余 4 位 |

**验证到什么程度。** 用当初的中间文件，这些脚本能重现发布的权重：从录音重新量化编码器，113 个矩阵逐位相同；词嵌入完全相同；解码器
重新导出了第 0、3 块和输出层，只有末尾几 KB 不同，那里是导出工具随机生成的资源名。第 4–6 步也从整理好的录音开始完整跑过：
发布版在第 4 步用的是 Core ML 版的 8 位编码器，所以重做的解码器权重接近但不相同（4 位部分 88%、6 位部分 79% 的数值一样），准确率在误差范围内
一致：300 条中文、525 条外语、1500 条中文分别是 94.67 / 92.02 / 92.43%，发布版是 94.63 / 92.19 / 92.51%。没跑过的：`scripts/setup.sh`、
`data/fetch.sh`、`data/fleurs.py`，以及从空文件夹一口气跑完 `scripts/build.sh`。

## 四个关键点

- **`k_proj` 要留 8 位。** 它最怕 4 位；留 8 位只多 15 MB，模拟误差减半。
- **要支持哪些语言，就用哪些语言校准。** 早先只用中文校准的 4 位版，中文看着正常，外语却掉了 5 个点，还有 3 条陷入无限重复。
- **GELU 要改写。** 神经引擎自带的 GELU 不准，换成 `x·σ(1.5957691·(x + 0.044715x³))` 就好了。
- **归一化先除以 `amax(|x|) + 1e-3`。** 先除一下，平方才不会超出 fp16。如果写成 `clamp_min(1e-3)`，离线编译（`xcrun coreai-build`）
  会悄悄漏掉神经引擎程序。

## 许可证

Apache License 2.0，见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。
