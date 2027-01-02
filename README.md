# Mimi from scratch

Re-implementation of **Mimi**, the neural audio codec from the Moshi paper
([Défossez et al., 2024, arXiv:2410.00037](https://arxiv.org/abs/2410.00037), §3.3).

## Phase two · frozen 118k codec

Use **`mimi_118k_ema`** for new token datasets. The [local ZIP](runs/handoff/mimi_118k.zip)
contains the EMA weights, inference code, dependencies list and [tokenization guide](runs/handoff/mimi_118k/README.md).
The full training checkpoint remains at `runs/wer02/ctc/last.pt`. The assets under
`runs/` stay local and are excluded from Git.

```bash
.venv/bin/python runs/handoff/mimi_118k/tokenize_audio.py --check
.venv/bin/python runs/handoff/mimi_118k/tokenize_audio.py speech.wav speech.safetensors
```

Keep the codec ID and weights SHA-256 with the tokens. Regenerate any earlier
tokens in a separate directory before using the 118k vocabulary.

## The model, in one picture

```
wav [B,1,T] @24kHz
  │
  ├─ SEANetEncoder (causal convs, strides 4·5·6·8 = 960)      → [B,512,T/960]   25 Hz
  ├─ Encoder Transformer (8 layers, causal, RoPE, ctx 250)     → [B,512,T/960]
  ├─ ConvDownsample1d (stride 2)                                → [B,512,T/1920]  12.5 Hz
  ├─ SplitResidualVectorQuantizer                               → codes [B,Q,T/1920]
  │     ├─ semantic VQ   (1 codebook)  ← distilled from WavLM (cosine loss)
  │     └─ acoustic RVQ  (Q-1 codebooks), run in parallel, outputs summed
  ├─ ConvTrUpsample1d (stride 2)                                → [B,512,T/960]
  ├─ Decoder Transformer                                        → [B,512,T/960]
  └─ SEANetDecoder (transposed convs)                           → wav_hat [B,1,T]
```

Training: **adversarial + feature-matching losses only** (no reconstruction loss),
multi-scale STFT discriminator, quantization applied to only 50% of the
sequences, WavLM semantic distillation on the first codebook.

## order of implementation

Each step has unit tests in `tests/` you can run with `pytest -x tests/test_<x>.py`.


| # | File | What you learn | Test |
|---|------|----------------|------|
| 0 | `mimi/config.py` | Read §3.3 and check every hyperparameter | — |
| 1 | `mimi/modules/conv.py` | Causal padding, why streaming needs it | `test_conv.py` |
| 2 | `mimi/modules/seanet.py` | SEANet encoder/decoder, receptive field | `test_seanet.py` |
| 3 | `mimi/modules/transformer.py` | RoPE, causal + local attention, LayerScale | `test_transformer.py` |
| 4 | `mimi/modules/resample.py` | 25 Hz → 12.5 Hz learnt resampling | `test_resample.py` |
| 5 | `mimi/quantization/codebook.py` | VQ, EMA updates, k-means init, dead codes, straight-through | `test_quantization.py` |
| 6 | `mimi/quantization/rvq.py` | Residual VQ, quantizer dropout, the **split** RVQ | `test_quantization.py` |
| 7 | `mimi/model.py` | Wiring it all together; 50% quantization trick | `test_model.py` |
| 8 | `mimi/losses/discriminator.py` | MS-STFT discriminator | `test_losses.py` |
| 9 | `mimi/losses/adversarial.py` | Hinge GAN loss, feature matching | `test_losses.py` |
| 10 | `mimi/losses/distillation.py` | WavLM teacher, cosine distillation | `test_losses.py` |
| 11 | `mimi/data.py` | Random 12 s crops at 24 kHz | — |
| 12 | `scripts/train.py` | GAN training loop, EMA of weights, optimizer groups | — |

## AI Use
To generate global architecture and tests with empty functions and todos, done step by step with the order given above with some ai guidance correcting implementations mistakes.
For training, adding evaluations metrics to the tensorboard and getting the data we chose were done by the AI
