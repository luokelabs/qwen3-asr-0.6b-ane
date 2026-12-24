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
- Not measured for this version: battery use, microphones in noisy rooms, other languages.
