# Mimi checkpoint comparison · 1.1 kbps

[Interactive table](checkpoint_comparison.html) · [Full data](checkpoint_metrics.csv)

The tables highlight the best retained local weights in each row. Kyutai is the reference. A dash means no measurement. The 103k branches, Ext 160k and CTC 110k have archived scores only. Phase two uses CTC 118k.

## Scores

### Word error rate

Whisper Base in English on LibriSpeech dev-clean. The 200 recordings contain 4,227 reference words. The 32 monitoring recordings contain 568 words and do not overlap the 200. Compare columns within a row.

| Metric | Kyutai | Base 100k | Ext 160k | Ext 168k | Control 103k | CTC 103k | CTC 110k | CTC 118k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WER · 200 · beam 5 ↓ | 8.54% | 46.98% | — | 49.40% | 36.20% | 29.34% | — | **30.33%** |
| WER · 200 · greedy ↓ | 9.13% | 43.03% | — | 51.67% | 33.90% | 36.24% | — | **34.02%** |
| WER · 32 · greedy ↓ | 10.56% | 50.88% | 60.04% | 59.51% | 41.73% | 39.44% | 37.15% | **40.49%** |

### Semantic codes

Within-speaker ABX error on Q0. Quick uses 231 recordings from four speakers. Full uses all 2,703 recordings. Some full results use GPU FP32 with TF32 disabled. See the methods below.

| Metric | Kyutai | Base 100k | Ext 160k | Ext 168k | Control 103k | CTC 103k | CTC 110k | CTC 118k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Quick ABX ↓ | 10.926% | 15.305% | 15.680% | 15.274% | 12.552% | 12.550% | 12.778% | **13.235%** |
| Full ABX ↓ | 9.396% | 15.422% | — | 15.803% | 12.380% | 12.633% | — | **12.676%** |

### Audio quality · 16 clips

Fixed four-second clips from LibriTTS-R dev-clean, used during training to monitor quality.

| Metric | Kyutai | Base 100k | Ext 160k | Ext 168k | Control 103k | CTC 103k | CTC 110k | CTC 118k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STOI ↑ | 0.9180 | 0.8790 | 0.8656 | 0.8667 | 0.8807 | 0.8822 | 0.8863 | **0.8861** |
| ViSQOL ↑ | 3.9893 | 3.5478 | 3.4318 | 3.4380 | 3.5815 | 3.5941 | 3.6162 | **3.6113** |
| WavLM cosine ↑ | 0.9468 | 0.8852 | 0.8572 | 0.8576 | 0.8919 | 0.9020 | 0.9003 | **0.9084** |
| MR-STFT ↓ | 1.2467 | 1.2594 | 1.3495 | 1.3732 | 1.2266 | 1.2278 | 1.2182 | **1.2083** |
| Log-mel distance ↓ | 1.2515 | 1.4702 | 1.8097 | 1.8221 | 1.3736 | 1.3767 | 1.3577 | **1.3300** |
| UTMOS ↑ | 3.8449 | 3.6785 | 3.4928 | 3.5416 | 3.7822 | 3.7761 | 3.8104 | **3.8002** |
| MOSNet ↑ | 3.2310 | 3.4191 | 3.4079 | 3.4257 | 3.4408 | 3.4282 | 3.4304 | **3.4298** |
| Speaker cosine ↑ | 0.6843 | 0.5071 | 0.4590 | 0.4607 | 0.5287 | 0.5153 | 0.5228 | **0.5259** |
| Clipped samples ↓ | 0.00000% | 0.00000% | 0.00000% | 0.00000% | 0.00000% | 0.00000% | 0.00000% | 0.00000% |
| Q0 perplexity  | 462.8 | 542.7 | 489.9 | 506.3 | 614.0 | 612.8 | 595.1 | 608.7 |
| Mean utilization  | 27.40% | 27.12% | 26.40% | 26.74% | 27.61% | 27.73% | 27.52% | 27.55% |

## Confirmation

### Audio quality · 64 clips

Independent LibriTTS-R confirmation clips. None of the 16 monitoring recordings are in this panel.

| Metric | Kyutai | Base 100k | Ext 168k | Control 103k | CTC 103k | CTC 118k |
|---|---:|---:|---:|---:|---:|---:|
| STOI ↑ | 0.9157 | 0.8692 | 0.8587 | 0.8720 | 0.8718 | **0.8781** |
| ViSQOL ↑ | 4.0159 | 3.5577 | 3.4694 | 3.5949 | 3.5996 | **3.6429** |
| WavLM cosine ↑ | 0.9500 | 0.8710 | 0.8476 | 0.8847 | 0.8909 | **0.9011** |
| MR-STFT ↓ | 1.2388 | 1.2502 | 1.3344 | 1.2203 | 1.2199 | **1.2026** |
| Log-mel distance ↓ | 1.2428 | 1.4599 | 1.7069 | 1.3688 | 1.3627 | **1.3258** |
| UTMOS ↑ | 3.8721 | 3.6979 | 3.5191 | 3.7607 | 3.7562 | **3.7911** |
| MOSNet ↑ | 3.1205 | 3.2553 | 3.2389 | 3.2800 | 3.3054 | **3.2573** |
| Speaker cosine ↑ | 0.6846 | 0.5276 | 0.4972 | 0.5425 | 0.5425 | **0.5506** |
| Clipped samples ↓ | 0.00000% | 0.00000% | 0.00000% | 0.00000% | 0.00000% | 0.00000% |

### Codebook perplexity · 64 clips

Q0 carries the semantic stream. Q1 to Q7 carry acoustic residuals. Perplexity is the exponential of token entropy. Higher values alone do not establish better audio.

| Metric | Kyutai | Base 100k | Ext 168k | Control 103k | CTC 103k | CTC 118k |
|---|---:|---:|---:|---:|---:|---:|
| Q0  | 795.0 | 1082.7 | 943.0 | 1283.7 | 1289.6 | 1274.4 |
| Q1  | 879.7 | 976.4 | 868.3 | 1113.0 | 1109.4 | 1119.0 |
| Q2  | 833.0 | 932.4 | 869.7 | 940.3 | 990.6 | 962.4 |
| Q3  | 883.2 | 915.9 | 888.5 | 915.8 | 910.2 | 908.2 |
| Q4  | 977.4 | 929.6 | 906.3 | 888.8 | 879.8 | 889.7 |
| Q5  | 905.8 | 883.3 | 893.1 | 886.2 | 887.0 | 886.6 |
| Q6  | 983.2 | 917.8 | 921.7 | 884.8 | 881.1 | 883.6 |
| Q7  | 998.4 | 898.7 | 874.4 | 900.9 | 917.2 | 883.4 |
| Mean across books  | 907.0 | 942.1 | 895.6 | 976.7 | 983.1 | 975.9 |

### Codebook utilization

Percentage of 2,048 entries observed per codebook. Coverage depends on the number of tokens in the panel.

| Metric | Kyutai | Base 100k | Ext 168k | Control 103k | CTC 103k | CTC 118k |
|---|---:|---:|---:|---:|---:|---:|
| Tokens per book  | 3200 | 3200 | 3200 | 3200 | 3200 | 3200 |
| Q0  | 49.37% | 64.89% | 58.79% | 73.44% | 74.41% | 73.63% |
| Q1  | 59.62% | 62.84% | 58.98% | 68.07% | 68.07% | 68.16% |
| Q2  | 61.96% | 60.99% | 59.03% | 61.18% | 63.57% | 61.96% |
| Q3  | 65.09% | 59.47% | 58.59% | 61.82% | 61.08% | 60.84% |
| Q4  | 67.19% | 61.43% | 59.57% | 60.11% | 61.04% | 60.84% |
| Q5  | 66.16% | 58.94% | 58.98% | 60.21% | 60.40% | 60.40% |
| Q6  | 67.38% | 59.38% | 59.47% | 59.77% | 58.01% | 60.35% |
| Q7  | 69.78% | 58.74% | 56.15% | 59.18% | 59.81% | 59.18% |
| Mean across books  | 63.32% | 60.83% | 58.70% | 62.97% | 63.30% | 63.17% |

## Emilia

### Audio quality · 16 clips

A separate Emilia panel with 12 English and four French recordings. Compare models on this panel only.

| Metric | Kyutai | Base 100k | Ext 168k | Control 103k | CTC 103k | CTC 118k |
|---|---:|---:|---:|---:|---:|---:|
| STOI ↑ | 0.9005 | 0.8076 | 0.7882 | 0.8106 | 0.8115 | **0.8137** |
| ViSQOL ↑ | 4.0345 | 2.9673 | 2.9173 | 3.0529 | 3.0463 | **3.0686** |
| WavLM cosine ↑ | 0.9308 | 0.7414 | 0.7241 | 0.7533 | 0.7577 | **0.7658** |
| MR-STFT ↓ | 1.6530 | **1.8657** | 2.0868 | 2.0967 | 2.1127 | 2.1865 |
| Log-mel distance ↓ | 1.9803 | **3.4460** | 3.7479 | 3.7377 | 3.7811 | 3.7989 |
| Clipped samples ↓ | 0.00078% | 0.00020% | 0.00020% | 0.00000% | 0.00000% | **0.00007%** |

### Codebook perplexity · 16 clips

Q0 carries the semantic stream. Q1 to Q7 carry acoustic residuals. Perplexity is the exponential of token entropy. Higher values alone do not establish better audio.

| Metric | Kyutai | Base 100k | Ext 168k | Control 103k | CTC 103k | CTC 118k |
|---|---:|---:|---:|---:|---:|---:|
| Q0  | 516.1 | 446.4 | 489.4 | 482.1 | 454.1 | 444.7 |
| Q1  | 436.2 | 328.1 | 391.0 | 225.3 | 219.9 | 258.5 |
| Q2  | 433.4 | 364.9 | 360.1 | 287.5 | 286.6 | 310.5 |
| Q3  | 441.3 | 334.4 | 361.1 | 368.8 | 383.2 | 361.4 |
| Q4  | 438.4 | 373.1 | 334.3 | 406.7 | 390.2 | 391.8 |
| Q5  | 443.7 | 350.1 | 322.4 | 393.9 | 385.4 | 435.4 |
| Q6  | 462.2 | 379.5 | 338.3 | 426.8 | 454.1 | 450.8 |
| Q7  | 458.1 | 363.8 | 354.3 | 427.0 | 447.2 | 437.9 |
| Mean across books  | 453.7 | 367.5 | 368.9 | 377.3 | 377.6 | 386.4 |

### Codebook utilization

Percentage of 2,048 entries observed per codebook. Coverage depends on the number of tokens in the panel.

| Metric | Kyutai | Base 100k | Ext 168k | Control 103k | CTC 103k | CTC 118k |
|---|---:|---:|---:|---:|---:|---:|
| Tokens per book  | 800 | 800 | 800 | 800 | 800 | 800 |
| Q0  | 28.12% | 26.46% | 27.25% | 28.03% | 26.90% | 27.15% |
| Q1  | 27.05% | 22.80% | 24.17% | 21.29% | 21.48% | 22.17% |
| Q2  | 26.61% | 23.29% | 23.73% | 22.36% | 23.19% | 23.54% |
| Q3  | 27.20% | 22.95% | 23.49% | 24.02% | 24.66% | 24.76% |
| Q4  | 27.39% | 24.95% | 23.39% | 25.29% | 24.95% | 25.00% |
| Q5  | 27.39% | 24.07% | 23.54% | 24.27% | 24.27% | 26.76% |
| Q6  | 28.12% | 24.80% | 23.78% | 25.78% | 27.20% | 26.71% |
| Q7  | 28.27% | 23.83% | 23.93% | 25.49% | 26.81% | 26.66% |
| Mean across books  | 27.52% | 24.15% | 24.16% | 24.57% | 24.93% | 25.34% |

## Codebooks

### Codebook perplexity · 16 clips

Q0 carries the semantic stream. Q1 to Q7 carry acoustic residuals. Perplexity is the exponential of token entropy. Higher values alone do not establish better audio.

| Metric | Kyutai | Base 100k | Ext 160k | Ext 168k | Control 103k | CTC 103k | CTC 110k | CTC 118k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q0  | 462.8 | 542.7 | 489.9 | 506.3 | 614.0 | 612.8 | 595.1 | 608.7 |
| Q1  | 449.8 | 483.3 | 441.2 | 452.4 | 525.6 | 523.8 | 531.6 | 523.7 |
| Q2  | 426.1 | 488.1 | 450.0 | 442.1 | 467.7 | 480.7 | 473.5 | 483.2 |
| Q3  | 435.4 | 498.4 | 476.6 | 459.3 | 457.8 | 460.6 | 450.1 | 468.9 |
| Q4  | 482.5 | 463.3 | 457.5 | 485.3 | 459.8 | 467.0 | 454.6 | 453.4 |
| Q5  | 449.2 | 463.6 | 461.8 | 473.6 | 454.1 | 471.0 | 437.7 | 446.6 |
| Q6  | 478.3 | 469.1 | 459.7 | 481.8 | 462.9 | 449.9 | 468.8 | 436.9 |
| Q7  | 505.2 | 480.0 | 451.7 | 462.8 | 465.2 | 451.8 | 462.0 | 465.3 |
| Mean across books  | 461.2 | 486.1 | 461.1 | 470.5 | 488.4 | 489.7 | 484.2 | 485.8 |

### Codebook utilization

Percentage of 2,048 entries observed per codebook. Coverage depends on the number of tokens in the panel.

| Metric | Kyutai | Base 100k | Ext 160k | Ext 168k | Control 103k | CTC 103k | CTC 110k | CTC 118k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tokens per book  | 800 | 800 | 800 | 800 | 800 | 800 | 800 | 800 |
| Q0  | 25.78% | 29.15% | 27.05% | 27.73% | 31.88% | 32.03% | 31.25% | 31.74% |
| Q1  | 26.37% | 27.05% | 25.59% | 26.12% | 28.56% | 28.61% | 28.96% | 28.47% |
| Q2  | 26.81% | 27.20% | 25.83% | 25.59% | 26.66% | 27.10% | 26.95% | 27.20% |
| Q3  | 27.05% | 27.64% | 27.39% | 26.76% | 26.61% | 26.76% | 26.37% | 26.86% |
| Q4  | 28.22% | 26.17% | 26.17% | 27.34% | 26.90% | 27.25% | 26.81% | 26.66% |
| Q5  | 27.69% | 26.32% | 26.81% | 27.05% | 26.86% | 27.54% | 25.93% | 26.71% |
| Q6  | 28.32% | 26.46% | 26.46% | 26.95% | 26.81% | 26.17% | 27.05% | 25.78% |
| Q7  | 28.96% | 26.95% | 25.93% | 26.37% | 26.56% | 26.42% | 26.86% | 26.95% |
| Mean across books  | 27.40% | 27.12% | 26.40% | 26.74% | 27.61% | 27.73% | 27.52% | 27.55% |

## WER detail

### 200 · beam 5

Every utterance is included. Repetition can inflate corpus WER. An extreme clip here has more than twice as many errors as reference words. This count is diagnostic only.

| Metric | Kyutai | Base 100k | Ext 160k | Ext 168k | Control 103k | CTC 103k | CTC 110k | CTC 118k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reconstructed WER ↓ | 8.54% | 46.98% | — | 49.40% | 36.20% | 29.34% | — | **30.33%** |
| Clean audio WER  | 5.42% | 5.42% | — | 5.42% | 5.42% | 5.42% | — | 5.42% |
| WER increase ↓ | 3.12 pp | 41.57 pp | — | 43.98 pp | 30.78 pp | 23.92 pp | — | **24.91 pp** |
| Median clip WER ↓ | 6.16% | 38.46% | — | 44.69% | 30.00% | 25.00% | — | **28.35%** |
| Clean median  | 2.24% | 2.24% | — | 2.24% | 2.24% | 2.24% | — | 2.24% |
| Words  | 4227 | 4227 | — | 4227 | 4227 | 4227 | — | 4227 |
| Errors ↓ | 361 | 1986 | — | 2088 | 1530 | 1240 | — | **1282** |
| Extreme clips  | 0 | 3 | — | 3 | 1 | 0 | — | 0 |

### 200 · greedy

Every utterance is included. Repetition can inflate corpus WER. An extreme clip here has more than twice as many errors as reference words. This count is diagnostic only.

| Metric | Kyutai | Base 100k | Ext 160k | Ext 168k | Control 103k | CTC 103k | CTC 110k | CTC 118k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reconstructed WER ↓ | 9.13% | 43.03% | — | 51.67% | 33.90% | 36.24% | — | **34.02%** |
| Clean audio WER  | 5.61% | 5.61% | — | 5.61% | 5.61% | 5.61% | — | 5.61% |
| WER increase ↓ | 3.52 pp | 37.43 pp | — | 46.06 pp | 28.29 pp | 30.64 pp | — | **28.41 pp** |
| Median clip WER ↓ | 6.90% | 42.74% | — | 48.64% | 31.38% | 29.71% | — | **30.22%** |
| Clean median  | 2.56% | 2.56% | — | 2.56% | 2.56% | 2.56% | — | 2.56% |
| Words  | 4227 | 4227 | — | 4227 | 4227 | 4227 | — | 4227 |
| Errors ↓ | 386 | 1819 | — | 2184 | 1433 | 1532 | — | **1438** |
| Extreme clips  | 0 | 0 | — | 3 | 0 | 1 | — | 1 |

### 32 · greedy

Every utterance is included. Repetition can inflate corpus WER. An extreme clip here has more than twice as many errors as reference words. This count is diagnostic only.

| Metric | Kyutai | Base 100k | Ext 160k | Ext 168k | Control 103k | CTC 103k | CTC 110k | CTC 118k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reconstructed WER ↓ | 10.56% | 50.88% | 60.04% | 59.51% | 41.73% | 39.44% | 37.15% | **40.49%** |
| Clean audio WER  | 6.34% | 6.34% | 6.34% | 6.34% | 6.34% | 6.34% | 6.34% | 6.34% |
| WER increase ↓ | 4.23 pp | 44.54 pp | 53.70 pp | 53.17 pp | 35.39 pp | 33.10 pp | 30.81 pp | **34.15 pp** |
| Median clip WER ↓ | 10.00% | 44.44% | 60.26% | 59.17% | 33.33% | 31.23% | 37.35% | **34.84%** |
| Clean median  | 1.67% | 1.67% | 1.67% | 1.67% | 1.67% | 1.67% | 1.67% | 1.67% |
| Words  | 568 | 568 | 568 | 568 | 568 | 568 | 568 | 568 |
| Errors ↓ | 60 | 289 | 341 | 338 | 237 | 224 | 211 | **230** |
| Extreme clips  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Training

### Last 500 updates

Averages over logged updates in the last 500 steps, except learning rates which show the final logged values. Training data, objectives, bandwidth and crop durations vary. Use these as diagnostics only.

| Metric | Kyutai | Base 100k | Ext 160k | Ext 168k | Control 103k | CTC 103k | CTC 110k | CTC 118k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logged updates  | — | 25 | 25 | 25 | 25 | 25 | 25 | 25 |
| Generator LR  | — | 0.0000400 | 0.0001420 | 0.0000200 | 0.0000400 | 0.0000400 | 0.0000400 | 0.0000400 |
| Discriminator LR  | — | 0.0000800 | 0.0002840 | 0.0000400 | 0.0000800 | 0.0000800 | 0.0000800 | 0.0000800 |
| Generator loss  | — | 3.6950 | 3.9433 | 3.5862 | 3.3917 | 3.4346 | 3.4181 | 3.4342 |
| Discriminator loss  | — | 1.6952 | 1.3401 | 1.4773 | 1.8949 | 1.8832 | 1.8878 | 1.8956 |
| Adversarial  | — | 1.6167 | 1.7420 | 1.5967 | 1.6032 | 1.6094 | 1.5896 | 1.5984 |
| Feature matching  | — | 0.5080 | 0.5471 | 0.4866 | 0.4197 | 0.4273 | 0.4208 | 0.4314 |
| Commitment  | — | 0.1911 | 0.1848 | 0.1703 | 0.1802 | 0.1868 | 0.2125 | 0.1910 |
| WavLM distillation  | — | 0.3632 | 0.3752 | 0.3595 | 0.3494 | 0.3500 | 0.3474 | 0.3457 |
| CTC  | — | — | — | — | — | 0.2280 | 0.2121 | 0.1699 |
| Weighted CTC  | — | — | — | — | — | 0.0068 | 0.0063 | 0.0051 |
| G gradient norm  | — | 130.2772 | 181.6748 | 342.3598 | 6.7376 | 6.3055 | 6.3938 | 7.4055 |
| D gradient norm  | — | 25.4463 | 114.9563 | 138.5550 | 1.7665 | 1.7525 | 1.9571 | 1.5505 |
| Batch kbps  | — | 0.6492 | 0.6876 | 0.6932 | 0.6492 | 0.6492 | 0.6271 | 0.6711 |
| Seconds per step  | — | 0.5916 | 0.3980 | 0.3948 | 0.4112 | 0.4576 | 0.4540 | 0.4528 |
| Batch usage  | — | 8.6% | 8.6% | 8.6% | 8.9% | 8.9% | 9.0% | 8.8% |

## Methods

Kyutai is the published kyutai/mimi model at revision 89091b3. Local scores use EMA weights. All reconstructions use eight 2,048-entry codebooks at 12.5 frames per second and 24 kHz mono. Nominal payload is 1.1 kbps before framing.

Base is the initial run. Ext continues Base 100k on a larger mix through 168k. Ext A started at 50k. Control and CTC start at Base 100k with four-second English crops. CTC adds the frozen recognition loss. CTC 118k continues CTC 103k.

Both 103k branches, Ext 160k and CTC 110k are archived evaluations. Their weights were not retained. Missing measurements are blank in the CSV and shown as dashes in the tables. No score was interpolated or copied from another step.

Beam 5 and greedy decoding can produce different repetitions. Keep the decoding method and sample set fixed. Metric differences from one run and a small panel can reflect sampling noise. MOSNet and UTMOS are predicted scores.

Full ABX for Ext 168k and the two 103k branches used GPU FP32 with TF32 disabled. The corresponding quick scores were cross-checked against CPU. References for the additional 200-clip Kyutai and Ext 168k tests reuse the same clean transcripts, checked by clip ID and decoder.

Audio panels and Whisper runs were matched by recording ID. The 64-clip panel is disjoint from the 16-clip LibriTTS-R panel. Each codebook yields 800 tokens on a 16-clip panel. The separate Emilia panel contains English and French speech.
