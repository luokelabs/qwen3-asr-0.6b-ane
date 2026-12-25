# Results

Whole recordings, greedy decoding. Chinese is scored after converting hypothesis and reference to Simplified characters. Mac numbers
are from a MacBook Pro M3 Pro (ANE). An iPhone 17 Pro Max gave the same text on every clip that was run on both (300 Chinese, 525
foreign, 156 digit recordings).

## Size and accuracy

| | INT8 reference | Earlier 4-bit version | **Released** | Smallest tried |
|---|---:|---:|---:|---:|
| Embeddings / encoder / decoder, MB | 311 / 192 / 598 | 311 / 192 / 344 | **165 / 136 / 337** | 165 / 109 / 315 |
| Total, MB | 1,106 | 852 | **643** | 593 |
| Chinese, 1,500 Common Voice clips | 92.60% | 92.04% | **92.51%** | 92.22% |
| 300 test clips (AISHELL 150, Common Voice 100, ASCEND 50) | 94.91% | 94.43% | **94.63%** | 94.56% |
| 7 foreign languages, 525 FLEURS clips | 92.76% | 87.41% | **92.19%** | 91.65% |
| Foreign clips stuck in endless repetition | 0 | 3 | **0** | 0 |

- "Earlier" is a decoder with everything at 4 bits except `down_proj` (INT8), calibrated on synthetic Chinese speech.
- "Smallest" uses 4 bits for the whole encoder except its output projections, and for `down_proj`. Core ML encoder, older norms.
- Same recipe as the release with a Core ML encoder and `clamp_min` norms: 92.51% on the 1,500 clips against 92.60% for INT8, a
  difference of −0.09 points (95% interval −0.29 to +0.11). On the 300 clips the 4- and 6-bit versions cannot be told apart.

## iPhone 17 Pro Max (A19 Pro, iOS 27)

| | Released | Same model with a Core ML encoder |
|---|---:|---:|
| Peak app memory, 300 clips | 609 MiB | 675 MiB |
| of which ANE | 479 MiB | 542 MiB |
| First load | 12.4 s encoder + 47.4 s decoder | 5.3 + 46.7 s |
| Later loads | 0.06 s | 0.07–0.08 s |
| First load after reinstalling the app over itself | 0.2 s | 5.4 s |

GPU time was 0 throughout. Median time per whole clip was 218 ms on a slightly warm phone and 274 ms on a hot one. Compare speeds only
at the same phone temperature.

## iPhone 15 Plus (A16, iOS 27.3), inside a live-transcription test app

Speaker model + this model, a 17-minute recording with several speakers and languages:

- App memory 212 MB at the start, 222 MB at the end, plus 580 MB of ANE memory for both models. iOS does not charge the ANE part to the
  app on this chip.
- 278 finished sentences: median 86 ms, 90% under 284 ms, slowest 869 ms. First load 67 s.

## ANE against GPU

Measured on 2026-12-25 with one Swift benchmark for all three. ANE: the released files. GPU: MLX Swift 0.32.3, encoder and decoder both on
the GPU, without padding and with pipelined decoding. "8-bit" is `mlx-community/Qwen3-ASR-0.6B-8bit`; "mixed" has the release's bit widths
with plain affine quantization and no GPTQ, was made only for this comparison and is not published.

| Median | iPhone 17 Pro Max: ANE | GPU 8-bit | GPU mixed | Mac mini M6: ANE | GPU 8-bit | GPU mixed |
|---|---:|---:|---:|---:|---:|---:|
| Encode 8 s of audio, ms | **10.1** | 37.2 | 48.0 | **6.7** | 18.0 | 22.4 |
| Prefill 64 rows, ms | **14.9** | 41.9 | 40.4 | **10.1** | 17.9 | 17.5 |
| Prefill 128 rows, ms | **28.4** | 56.6 | 54.0 | **19.3** | 24.7 | 23.8 |
| Prefill 256 rows, ms | **55.5** | 95.4 | 93.9 | **37.2** | 40.1 | 39.3 |
| Prefill 384 rows, ms | 82.6 | 75.2 | **72.6** | 55.5 | 30.1 | **28.9** |
| Prefill 447 rows, ms | 97.0 | 88.2 | **86.5** | 64.5 | 36.0 | **35.5** |
| Decode one token at a time, ms per token | 14.8 | 10.2 | **6.2** | 9.9 | 5.2 | **3.4** |
| Check a 64-token draft, ms | **18.4** | 44.0 | 43.1 | **13.0** | 19.1 | 18.5 |
| First token, 24 clips, ms | **41** | 85 | 104 | **27** | 38 | 39 |
| Live: end of speech to final text, 24 clips, ms | **59** | 115 | 141 | **38** | 52 | 53 |
| Whole clip, 300 clips, ms | 213 | 234 | **202** | 136 | 94 | **75** |
| Peak memory, GB | **0.6** | 1.3 | 1.0 | **0.7** | 1.5 | 1.2 |
| CPU cores in use, 300 clips | **0.06** | 0.43 | 0.42 | **0.08** | 0.40 | 0.50 |
| Energy: encode 8 s of audio, J | **0.08** | 0.36 | 0.44 | **0.12** | 0.46 | 0.57 |
| Energy: prefill 256 rows, J | **0.35** | 0.70 | 0.68 | **0.54** | 1.22 | 1.16 |
| Energy: decode 100 tokens, J | 10.5 | 8.9 | **5.3** | 14.5 | 10.0 | **7.9** |
| Energy: whole clip (6.3 s), J | 2.0 | 2.1 | **1.9** | 3.2 | 3.0 | **2.8** |
| Energy: live transcription of a clip (6.3 s), J | **4.7** | 8.1 | 6.9 | **6.9** | 11.3 | 10.8 |
| Accuracy, 300 Chinese clips | 94.63% | 94.93% | 88.08% | same text | same text | same text |

- GPU 8-bit minus ANE is +0.31 points (95% interval −0.09 to +0.73). The mixed version got stuck repeating on one clip; without that
  clip the three score 94.98 / 95.29 / 94.67%.
- "Live" transcribes the clip again about once a second with the previous text as a draft. The clips were fed back to back, so the energy
  covers the model's work only, not the screen or microphone while someone speaks.
- Energy is power during a 30 s (iPhone) or 40 s (M6) window minus idle power around it, averaged over two rounds in opposite order.
  iPhone: battery gauge through Xcode's Power Profiler, taking the battery as 19 Wh, so absolute values may be off by 10–20%; the phone
  was warm and the two rounds differ by up to about 25%. Whole-clip energy on the iPhone is therefore a tie. M6: power sensor of the whole
  machine, rounds within about 6%.
- On both devices the GPU took longer for 256 rows than for 384. We did not find out why. The energy row uses 256 rows, which is
  unfavourable to the GPU.
- The benchmark's ANE host code scans a draft's results in one pass and runs a one-row output head for single tokens. `asr_ane.py` in this
  repository has not been compared with it for speed. The text on the 300 clips scores the same 94.63%.
- Not measured on the GPU: foreign languages, long recordings, other iPhones.

## What did not work or did not help

- **`k_proj` at 4 bits**: simulated error (KL to the source) 0.081; at 8 bits 0.038.
- **3-bit weights**: the Core AI tools store 2, 4 and 6 bits.
- **All-4-bit encoder**: 96 MB instead of 109, clearly worse output for 13 MB.
- **Blocking the language "None"** (needed on the 1.7B with hot words and automatic language): never triggered here in 903 clips. On
  silence the model then answers ` none` in lower case, so the block is weak.

## Reproducing the numbers

`eval/accuracy.py` gives 94.63% on the 300 clips when `torch` is not installed, and 94.58% with everything in `requirements.txt`: transformers
then computes the log-mel features with torch instead of numpy, and 4 of the 300 texts change by a character or two.

## Limits

- The 1,500 clips and the development set were used to choose the variant. The foreign test clips are disjoint from the calibration
  clips but come from the same corpus.
- The ASCEND calibration and development clips share speakers.
- Not measured for this version: microphones in noisy rooms, other languages.
