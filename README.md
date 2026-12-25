# Qwen3-ASR-0.6B on the Apple Neural Engine

The scripts that turn **Qwen3-ASR-0.6B** into a 643 MB Core AI model whose audio encoder and text decoder both run on the
**Apple Neural Engine (ANE)** of a Mac or an iPhone, and a small Python runtime to try it.

[中文说明](README_zh.md) · Weights: [Hugging Face](https://huggingface.co/luokelabs/Qwen3-ASR-0.6B-CoreAI-ANE) ·
1.7B version: [qwen3-asr-ane](https://github.com/luokelabs/qwen3-asr-ane) · Results and what did not work: [docs/results.md](docs/results.md)

> Research release from Luoke Labs. No support or update guarantees.

| | INT8 reference (1.1 GB) | **This model (643 MB)** |
|---|---:|---:|
| Chinese, 1,500 clips | 92.60% | **92.51%** |
| Chinese + code-switched, 300 clips | 94.91% | **94.63%** |
| 7 foreign languages, 525 clips | 92.76% | **92.19%** |

iPhone 17 Pro Max: 609 MiB peak app memory, no GPU use, about 60 s for the first load and 0.06 s afterwards.

## ANE against GPU

| Median | iPhone 17 Pro Max: **ANE** | GPU 8-bit | GPU mixed | Mac mini M6: **ANE** | GPU 8-bit | GPU mixed |
|---|---:|---:|---:|---:|---:|---:|
| Live transcription, end of speech to final text | **59 ms** | 115 ms | 141 ms | **38 ms** | 52 ms | 53 ms |
| Live transcription, energy per clip (6.3 s) | **4.7 J** | 8.1 J | 6.9 J | **6.9 J** | 11.3 J | 10.8 J |
| Whole clip at once, 300 clips | 213 ms | 234 ms | **202 ms** | 136 ms | 94 ms | **75 ms** |
| Whole clip at once, energy per clip (6.3 s) | 2.0 J | 2.1 J | **1.9 J** | 3.2 J | 3.0 J | **2.8 J** |
| Peak memory | **0.6 GB** | 1.3 GB | 1.0 GB | **0.7 GB** | 1.5 GB | 1.2 GB |

- **Live transcription** (the clip is transcribed again about once a second, with the previous text as a draft): the ANE is faster and uses 32–42% less energy.
- **Whole clips**: the GPU is clearly faster on the M6; on the iPhone the three are close. Writing one token at a time is the ANE model's weak spot, because every token costs a full 64-row call.
- GPU = MLX Swift. "8-bit" is `mlx-community/Qwen3-ASR-0.6B-8bit`: 94.93% on the 300 Chinese clips against 94.63% here, a difference within noise. "Mixed" has this model's bit widths without GPTQ. We made it only for this comparison, it is not published, and it scored 88.08%, mostly because one clip got stuck repeating (94.67% without that clip, against 94.98% for the ANE).
- Energy is whole-device power minus idle. On the iPhone it comes from the battery gauge: absolute values may be off by 10–20%, and the phone was warm. The ANE runs used a Swift benchmark app; the speed of `transcribe.py` was not measured.

Per-step times and energy: [docs/results.md](docs/results.md#ane-against-gpu).

## Try it

Apple silicon Mac with macOS 27, Xcode 27 command line tools, Python 3.13.

```bash
scripts/setup.sh          # venv, ANEMLL Forge at the tested commit, Swift bridge
scripts/download.sh       # the model, 645 MB
.venv/bin/python transcribe.py models/Qwen3-ASR-0.6B-CoreAI-ANE recording.m4a --language auto
```

## Rebuild it

```bash
scripts/setup.sh --bench && scripts/download.sh --src     # + test set and scorer, + the 8-bit source checkpoint
data/fetch.sh                                             # calibration recordings, several GB
scripts/build.sh                                          # models/Qwen3-ASR-0.6B-CoreAI-ANE-build
.venv/bin/python eval/accuracy.py models/Qwen3-ASR-0.6B-CoreAI-ANE-build bench check foreign
```

| Step | Script | What it does |
|---|---|---|
| 1 | `data/` | Common Voice, ASCEND and FLEURS clips, split so that calibration, development and test sets share no sentences |
| 2 | `quant/encoder_gptq.py`, `export/encoder.py` | GPTQ layer by layer: layers 0–5 at 4 bits, 6–17 at 6 bits, output projections at 8 bits |
| 3 | `quant/embed.py` | Token embeddings kept in the source's own 8-bit form, which expands to exactly the same fp16 values |
| 4 | `quant/encoder_gptq.py k8`, `export/decoder.py` | An 8-bit reference model; its transcripts label the Chinese calibration clips |
| 5 | `quant/decoder_calib.py`, `quant/decoder_gptq.py` | Hessians from 646 real prompts, a third of them with a hot-word list and automatic language; GPTQ at 4 and 6 bits |
| 6 | `export/decoder.py` | 4 chunks of 7 layers + head in Core AI, `k_proj` INT8, `down_proj` 6-bit, the rest 4-bit |

**How far this was checked.** With the original intermediate files these scripts reproduce the released weights: all 113 encoder
matrices are bit-identical when quantized again from the recordings, the embeddings are identical, and the decoder packages
(chunks 0 and 3 and the head were re-exported) differ only in the last few kilobytes, where the exporter writes random resource names.
Steps 4-6 were also run in full, starting from the prepared recordings. The release used a Core ML build of the 8-bit encoder in step 4, so
the decoder weights come out close, not identical (88% of the 4-bit and 79% of the 6-bit values are equal), and the accuracy is the same
within noise: 94.67 / 92.02 / 92.43% on the 300 Chinese, 525 foreign and 1,500 Chinese clips, against 94.63 / 92.19 / 92.51% for the release.
Not run: `scripts/setup.sh`, `data/fetch.sh` and `data/fleurs.py`, and `scripts/build.sh` as one piece from an empty folder.

## Four things that mattered

- **`k_proj` must stay at 8 bits.** It is the matrix group most sensitive to 4 bits: keeping it at 8 halved the simulated error for 15 MB.
- **Calibrate on every language you care about.** An earlier 4-bit version, calibrated on Chinese only, looked fine in Chinese and lost
  5 points on foreign languages, with three clips stuck in endless repetition.
- **GELU.** The ANE's own GELU is inaccurate; `x·σ(1.5957691·(x + 0.044715x³))` fixes it.
- **Norms divide by `amax(|x|) + 1e-3`.** Dividing first keeps the squares inside fp16. Written with `clamp_min(1e-3)` instead, the
  offline compiler (`xcrun coreai-build`) silently leaves out the ANE program.

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
