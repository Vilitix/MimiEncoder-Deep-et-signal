# Mimi experiment notes · Word errors and training context

31 December 2026 · RTX 5070 Ti · 24 kHz mono · 12.5 codec frames/s

[Compare checkpoints and listen to matched clips](checkpoint_comparison.html) · [Read the metric tables](checkpoint_comparison.md) · [Download the evaluation data](checkpoint_metrics.csv)

**Phase two uses the frozen 118k CTC EMA codec.** The [local handoff](../runs/handoff/mimi_118k.zip) includes the encoder, quantizer, decoder and tokenization helper. Its [manifest](../runs/handoff/mimi_118k/codec.json) identifies the vocabulary as `mimi_118k_ema`. Keep older token caches separate.

On the 64-clip panel, 118k led the local models on seven of eight acoustic metrics. The 103k CTC model had a slightly lower 200-clip beam-search WER (29.34% versus 30.33%). Their full ABX error rates were close (12.63% and 12.68%). Both 103k checkpoints were retired after evaluation. Their measurements and listening examples remain available. The following sections document the earlier experiments.

## Where the word errors appear

We used the same 32 LibriSpeech dev-clean utterances, 568 normalized reference words and Whisper base recognizer throughout. The [scorer](../mimi/speech_metrics.py) uses English, CPU int8 inference, greedy decoding and no conditioning on earlier text. WER counts substitutions, deletions and insertions divided by the number of reference words. It measures the recognizer's errors and is only a proxy for human intelligibility.

| Input to Whisper | Errors | WER ↓ |
|---|---:|---:|
| Original recordings | 36 | 6.34% |
| Kyutai Mimi, 8 codebooks | 60 | 10.56% |
| Our 100k EMA, continuous latent bypass | 126 | 22.18% |
| Our 100k EMA, 8 codebooks | 289 | 50.88% |
| Our 168k EMA, 8 codebooks | 338 | 59.51% |

The eight-codebook paths use 1.1 kbps nominal payload. The bypass sends the continuous encoder output directly to the decoder and has no comparable bitrate. It removes the quantizer projections and discrete assignment together. At 100k this reduced WER by **28.70 percentage points**, with fewer errors on 28 utterances, three ties and one regression. This identifies a problem somewhere in the quantized path, including how the decoder uses the codes. It does not isolate a particular codebook or establish an achievable WER at 1.1 kbps.

One minimum-edit alignment for 100k gives **225 substitutions, 25 deletions and 39 insertions**. Different tie-breaking can change the breakdown. Even on the 16 utterances that Whisper recognized perfectly from the original audio, our 100k reconstruction produced 109 errors in 210 words. The 32-clip panel is small. Confirm any gain on at least 200 additional fixed utterances with the same recognizer settings.

Local evidence includes the [100k transcriptions](../runs/B_100k/extended/wer_0100000.json), [bypass transcriptions](../runs/B_100k/wer_unquantized_diagnostic.json), [Kyutai reference](../runs/kyutai/extended/wer_0000000.json) and [168k comparison](../runs/extension01/results.md). Files under `runs/` are local experiment artifacts.

## What the semantic loss already teaches

The [training loop](../scripts/train.py) includes `distill` at weight 1.0. A learned linear head maps the quantized semantic stream Q0 from 512 to 1,024 dimensions. The target is the frozen WavLM-large representation of the original speech, pooled to approximately 12.5 Hz. The [loss](../mimi/losses/distillation.py) averages one minus cosine similarity over corresponding frames.

- Every example contributes to Q0 distillation, including examples whose decoder receives continuous latents. The semantic branch is computed before the decoder input mask.
- The [isolated gradient check](../runs/B_100k/semantic_gradient_diagnostic.json) on the 100k training weights found nonzero gradients in the distillation head, both semantic projections and the encoder. The loss alone gave no gradient to the decoder, acoustic branch or frozen teacher. The codebook entries update by exponential moving average. Commitment loss separately encourages the encoder outputs to stay close to the selected vectors.
- The pooled target is one frame shorter on all four tested durations. The loss compares the overlapping prefix, leaving the last codec frame without direct distillation. This affects 1/25 frames at 2 s, 1/50 at 4 s, 1/100 at 8 s and 1/150 at 12 s. Check temporal alignment before changing the pooling rule.

The [validation WavLM score](../mimi/evaluation.py) compares the original and **decoded waveforms** through WavLM. The training loss compares **Q0** with the original waveform's WavLM features. They answer different questions. On the same 16 four-second monitoring clips, 100k scored 0.885 and Kyutai scored 0.947. The 100k score was 0.871 on the separate 64-clip panel. None of these scores is a word accuracy percentage.

On the [32 whole utterances used for WER](../runs/B_100k/wer_wavlm_diagnostic.json), I recomputed cosine similarity for the 100k EMA from the clean and reconstructed 16 kHz audio passed to Whisper, resampled to the teacher wrapper's 24 kHz input. The mean was **0.708**, with a Spearman rank correlation of **−0.60** between per-utterance similarity and WER. Three of the five clips above 0.80 still had WER of at least 44%. This small sample suggests the metric is informative but cannot replace WER. The recordings, durations and resampling path differ from the 64-clip evaluation, so the two means cannot isolate a duration effect.

## Why longer crops might help

Six separate 2 s crops and one continuous 12 s excerpt contain the same nominal time. At equal speech rates and with no padding, they contain roughly the same amount of speech. Splitting a continuous excerpt into six creates five internal boundaries. A boundary can split a word and resets the causal history. Random crops can also start or end inside words. A batch dimension never passes context between examples. Longer crops preserve more pronunciation and phrase context, while shorter crops can cover more speakers per update.

The [dataset](../mimi/data.py) samples a crop per eligible file and zero-pads short recordings. The [file inventory](../runs/extension01/speed/context_dataset.json) gives the following expectations for a 50/50 mix by example. They exclude silence already in the recordings.

| Crop | Files long enough in original / extension | Expected padded fraction | Hours left if short files are excluded |
|---|---:|---:|---:|
| 2 s | 43,029 / 36,697 | 1.29% | 196.2 |
| 4 s | 33,212 / 33,598 | 6.36% | 185.1 |
| 8 s | 17,076 / 19,952 | 22.15% | 136.2 |
| 12 s | 8,176 / 10,268 | 37.25% | 85.7 |

For the original 98.24-hour pool alone, 4 s crops would average 11.65% padding. Requiring at least 4 s in both arms of the comparison retains 88.1 hours there. Apply the same minimum length to both arms to avoid changing which utterances are eligible.

## Measured cost on the RTX 5070 Ti

Each update covers 16 seconds and 200 codec frames. We loaded a private copy of the 100k training checkpoint for each shape and split the same two eight-second excerpts per update. All runs used identical codebook-count draws, FP32 settings, cuDNN autotuning, compiled Transformer stacks, WavLM, both optimizer updates and EMA. We timed 20 synchronized updates after five warmup updates. I/O, startup, validation and checkpoint writes are excluded.

| Batch × crop | Median update | Time increase | Peak allocated VRAM | 3,000 updates |
|---|---:|---:|---:|---:|
| [8 × 2 s](../runs/extension01/speed/context_2s.log) | 377.2 ms | baseline | 8.63 GiB | 18.9 min |
| [4 × 4 s](../runs/extension01/speed/context_4s.log) | 393.7 ms | 4.4% | 8.67 GiB | 19.7 min |
| [2 × 8 s](../runs/extension01/speed/context_8s.log) | 425.6 ms | 12.8% | 8.70 GiB | 21.3 min |

Doubling the crop adds about 49 seconds per 3,000 updates. With fixed total audio, convolutions process similar numbers of samples. The attention score matrices grow with the square of sequence length per example, so halving the batch while doubling the length doubles the total number of attention scores. The measured cost of the full step grows much more slowly. Keeping eight examples and doubling their length would instead double the audio budget and was not tested.

To reproduce the timing from the repository root, run the following with the GPU idle.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2
for seconds in 2 4 8; do
  .venv/bin/python -m scripts.bench_step --checkpoint runs/B_100k/step_100000.pt \
    --crop-seconds "$seconds" --cudnn-benchmark --compile-transformers default
done
```

## Recognition loss pilot · wer01

The mean of the last 100 logged `distill` values at 30k, 50k, 80k and 100k was 0.425, 0.405, 0.391 and 0.363 respectively. These are sampled training values logged every 20 steps. A loss of 0.363 corresponds to a mean cosine of about 0.637 between the projected Q0 and the teacher. During the extension the loss fell from 0.383 near 105k to 0.368 near 168k. The final WER was worse than at 100k. Improving the representation objective alone gives no guarantee that the decoder preserves words.

The [pilot](../scripts/wer_pilot.py) starts **two independent 3,000-update runs** from the full B 100k checkpoint. Both use identical seeds, 4 × 4 s per update, the saved optimizer states and WSD floors of 4e-5 for G and 8e-5 for D. Each processes 13 h 20 min of crops. Both retain quantizer dropout, 50% quantized decoder inputs, WavLM distillation, adversarial loss, feature matching and commitment loss. Both use only the 18,326 LibriTTS-R training files of at least four seconds (44.37 h available). The English teacher would give unsuitable targets for French. This pilot tests the loss at fixed length and data. A comparison with 100k alone cannot isolate the effect of longer clips.

| Arm | Additional generator loss |
|---|---|
| control | None |
| ctc | 0.03 × mean CTC loss per target character |

The [new loss](../mimi/losses/asr.py) uses frozen [Wav2Vec2 Base 960h](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156) on normalized 16 kHz audio. The recognizer produces a greedy character sequence from each clean crop. This provides a target for the exact excerpt even when words are cut at the edges. CTC sums over possible alignments of that sequence to the decoded audio. Gradients travel through the recognizer into the waveform and codec. They leave the target and recognizer weights fixed. Empty targets are excluded. The recognizer can make mistakes, so this is noisy supervision. It adds no cost to codec inference.

On [12 calibration batches](../runs/wer01/calibration.log) the median ratio of raw CTC gradient norm to the gradient norm from adversarial plus weighted feature matching was 6.75 over codec parameters. A weight of 0.03 gives a median ratio of about 20% before clipping. This is an initial scale estimate. It is neither a fraction of the total gradient nor an optimal weight. TensorBoard logs `asr_ctc` and `asr_weighted` for the CTC arm. Total generator loss includes a different term in each condition, so compare common metrics instead.

At 103k, compare both EMA codecs at 1.1 kbps with the original 100k EMA. The primary comparison is **CTC versus control on 200 additional fixed LibriSpeech dev-clean utterances** using independently trained Whisper base and reference transcripts. The original 32 utterances remain a monitoring panel. Inspect both WERs, UTMOS, speaker similarity, quick ABX and validation audio before using the new codec. Improvement against the control alone can still leave the original checkpoint ahead. A single seed and short budget only screen for a promising direction.

Local outputs are under `runs/wer01/{baseline,ctc,control}/extended`. The launcher writes `runs/wer01/results.json` after scoring. It saves each branch to its own `last.pt` every 1,000 updates. Reproduce in a fresh directory with the cached teacher at `data/metrics/asr_ctc` and the existing evaluation assets.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2 \
  .venv/bin/python -m scripts.wer_pilot --out runs/wer01_repeat
```

## Separate follow-up experiments

1. **Context.** Start both arms from the full 100k checkpoint, using the original pool, matched seeds and the same learning rates of 4e-5 for G and 8e-5 for D. Compare `--batch-size 8 --segment-seconds 2` and `--batch-size 4 --segment-seconds 4`. Pass `--min-train-seconds 4` to both, keeping the validation clips unchanged. Use separate output directories and an initial target of `--steps 103000`. The timing run alone cannot tell us whether WER improves.
2. **Bitrate specialization.** The current [quantizer](../mimi/quantization/rvq.py) samples one to seven acoustic codebooks uniformly per batch. Q0 is always computed. Each sequence uses the quantized decoder input with probability 0.5. Thus approximately 0.5 × 1/7 = **7.14%** of sequences reach the decoder through all eight discrete codes. This is a decoder exposure rate, not the fraction of examples teaching Q0. First increase the frequency of all eight codebooks while keeping the bypass probability fixed. Then test reducing the bypass. Monitor lower bitrates if scalability matters.
3. **Content supervision.** If the recognition loss helps, repeat with another seed before scaling up. If it only improves its own training objective, inspect the clean pseudo-transcripts and compare with aligned human labels. Keep Q0 distillation when testing each change.

Use WER as the primary selection metric with fixed decoding and bitrate. Monitor UTMOS, speaker similarity, ABX and blind listening for regressions. Changing encoder or codebook weights can invalidate cached tokens, so keep the phase-two codec frozen while comparing branches.

Related reading includes the [Moshi training recipe, section 3.3](https://kyutai.org/Moshi.pdf) and [Yi and Kim on supervising decoded speech with linguistic losses](https://arxiv.org/abs/2602.06213).
