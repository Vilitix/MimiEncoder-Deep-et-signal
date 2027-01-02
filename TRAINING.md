# Mimi training and evaluation

See [Mimi training compute and scaling](MIMI_SCALING.md) for Kyutai's published
run data, measured RTX 5070 Ti throughput and the next experiments to run.

## Local run

The training root is `data/train`. Keep the held-out LibriTTS-R development
split under `data/val`. The loader searches both roots recursively for WAV and
FLAC files. Do not mix development audio or generated samples into training.

For a short run, start with the following command and
choose a new output directory for each experiment.

```bash
uv sync --locked --extra dev
uv run --extra dev python -m scripts.train \
  --data data/train --val-data data/val --out runs/pilot01 \
  --batch-size 8 --segment-seconds 2 --grad-clip 1 \
  --steps 1000 --log-every 20 --save-every 500 \
  --val-every 250 --val-clips 16 --tensorboard 6006
```

Open [local TensorBoard](http://127.0.0.1:6006/) during training. After exit,
use `uv run --extra dev tensorboard --logdir runs --host 127.0.0.1 --port 6006`.
The last checkpoint is `last.pt`. To continue a run, pass its path via
`--resume`, keep the same output directory, data, validation settings and
teacher layer, and increase `--steps` to the new total.

## Warmup, stable learning rate and decay (WSD)

The default remains constant at 8e-4. Use `--warmup-steps 500` alone for
linear warmup followed by a constant rate. Adding `--decay-steps` enables
cosine decay. The one-hour comparison against `debug01` uses a fresh model
and these settings. Choose a new output directory for repeats.

```bash
uv run --extra dev python -m scripts.train \
  --data data/train --val-data data/val --out runs/wsd01 \
  --batch-size 8 --segment-seconds 2 --grad-clip 1 --seed 0 \
  --lr 8e-4 --disc-lr 8e-4 --warmup-steps 500 --warmup-start-factor 0.01 \
  --schedule-steps 5500 --decay-steps 1100 --min-lr-factor 0.1 \
  --steps 6000 --max-minutes 59.5 --log-every 20 --save-every 500 \
  --val-every 250 --val-clips 16 --tensorboard 6006
```

## Interpreting the charts

Validation runs at the requested interval and the final step. It uses
deterministically selected four-second center crops with no padding or gain,
the EMA model, and all eight codebooks at 12.5 frames/s × 11 bits × 8 =
1.1 kbps nominal payload. The default panel contains up to 64 clips.
Keep the panel size and data fixed across comparisons. Each JSON report in
`validation/1.1kbps/` includes the ordered source files and scores.
The first two references and each reconstruction are saved as WAV files and
as TensorBoard Audio under `listening/1.1kbps`. Compare the same clip number
at different steps. The WAV container itself is uncompressed.

| TensorBoard tag under `val/1.1kbps` | Interpretation |
|---|---|
| `mr_stft` | Lower is better. Mean spectral convergence plus log-magnitude L1 at FFT sizes 256, 512, 1024 and 2048. |
| `log_mel` | Lower is better. Existing multi-scale log-mel L1 plus MSE at seven FFT sizes. |
| `stoi` | Higher indicates better predicted intelligibility. Computed with pystoi. |
| `visqol_moslqo` | Higher is better (1–5). ViSQOL Python port, 16 kHz speech mode, polynomial mapper. |
| `wavlm_cosine` | Higher indicates more similar pooled WavLM features for input and reconstruction. Uses the same frozen teacher as training, so this is not an independent evaluator. Omitted with `--no-distill`. |
| `perplexity/qN` | Effective code count, exp(entropy) of the pooled index histogram. |
| `utilization/qN` | Fraction of the 2,048 entries observed over the panel. |
| `tokens/qN` | Number of observations per codebook. Compare usage at similar token counts. |
| `clipped_fraction` | Fraction outside [-1, 1] before limiting the waveform for listening and scoring. |

These metrics do not change the training losses. Speech scores are averaged
per valid clip. Check `stoi_clips` and `visqol_moslqo_clips` for missing values.
ViSQOL is installed with the dev extra and skipped if unavailable. The
English clean-speech panel does not measure French or conversational quality.

Training logs use `train_window/` for the same codebook statistics accumulated
since the last log. Quantizer dropout can reduce the token count for deeper
levels. With 16 four-second clips there are only 800 tokens per level during
validation, so utilization can reach at most 39.1%. Watch trends and sudden
drops alongside `grad_norm/g`, `grad_norm/d`, losses and listening samples.

## Data sources

- [LibriTTS-R](https://www.openslr.org/141/) supplies `train_clean_100.tar.gz`
  and `dev_clean.tar.gz`. Verify with the published MD5 sums and extract the
  WAV members under separate training and validation roots.
- [Emilia-YODAS](https://huggingface.co/datasets/Amphion/Emilia-Dataset)
  supplies the additional English and French speech. With approved access
  and a logged-in Hugging Face account, run
  `uv run --extra dev python -m scripts.prepare_emilia` to prepare approximately
  30 and 15 hours respectively. The importer downloads whole shards into
  `data/archives` and stops converting once each duration is reached.
  It keeps non-silent clips at least two seconds long with a declared
  sample rate of at least 24 kHz. Mono 24 kHz FLAC preserves the decoded
  audio without restoring frequencies lost in the source MP3s.

The sampler chooses one crop per eligible file per epoch. Source proportions
during training therefore depend on clip counts and can differ from proportions
by audio duration. Clips shorter than the crop are zero-padded.

## Batch size and learning rate experiments

The `wsd02` reference uses 8 × 2 s, no accumulation, both peaks at 8e-4,
1,000 warmup updates and a 100,000-update schedule with 20,000 decay steps.
Training stops at 25,000 for review, during the plateau. Validation runs every
500 updates and the checkpoint is replaced every 1,000. The final comparison
with `wsd01` covers their matching validation steps only. That run had an earlier
warmup endpoint and began decaying at 4,400.

## search01 · learning rates, accumulation and the Kyutai reference

This is one successive-halving bracket inspired by [Hyperband](https://arxiv.org/abs/1603.06560).
The earlier `wsd02` service was stopped after its first checkpoint. All search
candidates start afresh. A dedicated data generator aligns shuffled examples
and worker crops across candidates. Each promotion resumes the model, EMA and
both optimizers and starts a fresh data stream seeded by the previous budget.
This changes the order compared with the earlier exploratory runs.

| Candidate | Generator peak | Discriminator peak | Audio/update |
|---|---:|---:|---:|
| A | 8e-4 | 8e-4 | 16 s |
| B | 4e-4 | 8e-4 | 16 s |
| C | 1e-3 | 8e-4 | 16 s |
| D | 1.6e-3 | 8e-4 | 16 s |
| E | 8e-4 | 4e-4 | 16 s |
| Best LR pair with accumulation ×2 and ×4 | inherited | inherited | 32 and 64 s |

The budget unit is a microbatch of 8 × 2 s. Screen all five rates at
5,000 units, then the two accumulation variants at the same exposure.
Advance the top three to 10,000 units, then the top two to 25,000 units.
These are cumulative budgets of 22.22, 44.44 and 111.11 nominal hours.
The last round means 25,000, 12,500 or 6,250 optimizer updates according
to accumulation. The 1,000-unit warmup and validation intervals are scaled
accordingly. All rounds stay on the plateau after warmup. This bracket
does not measure the effect of the final decay or search all LR/batch pairs.

`--accum-steps K` averages D gradients, clips once and steps D, then
averages G gradients through the updated D, clips once and steps G.
For K > 1 a generator pass without gradients is replayed with restored RNG
and quantizer buffers so codebook EMA updates count once per microbatch.
The replay costs extra compute. Dropout is sampled per microbatch and
weight EMA is updated once per optimizer update. Track elapsed time in each
`done_*.json` alongside nominal hours in TensorBoard.

Rank by the mean of the last three validation scores, each given by
`(STOI + (ViSQOL - 1) / 4) / 2`. This is a project-specific heuristic giving
equal weight to intelligibility and perceived quality. Inspect the other
metrics and saved audio as well. Non-finite training failures are excluded.
The selection panel contains 16 fixed four-second English development clips.
The winner and runner-up are evaluated again on 64 different clips from
the same development split. They may share speakers with the selection
panel. This is a single-seed search and does not establish a universal optimum.

[Kyutai Mimi](https://huggingface.co/kyutai/mimi) is evaluated from pinned
safetensors at 24 kHz with eight 2,048-entry codebooks and exactly 50 frames
per four-second crop. The pretrained model is excluded from selection.
Use the same WavLM teacher, STOI and polynomial speech ViSQOL on all runs.
The official checkpoint is a quality reference with a different training
budget. The local WavLM teacher is also a training target.

### Reading the results

- **ABX error (%) ↓** follows [Moshi §5.2](https://arxiv.org/pdf/2410.00037#page=23).
  Only the projected semantic VQ output is used. At 12.5 Hz, compare two
  instances of a triphone and a third with a different middle phone, all
  from the same speaker. The local implementation follows the
  [Libri-Light evaluator](https://github.com/facebookresearch/libri-light/tree/main/eval)
  with its item boundaries, angular distance, path-normalized DTW, groups
  capped at ten, half-errors on ties and averaging over contexts, speakers,
  then ordered phone contrasts. Sampling is seeded for repeatability.
  The quick panel uses four fixed speakers (231 utterances). Full ABX uses
  all 2,703 [LibriSpeech dev-clean](https://www.openslr.org/12) utterances.
  Compare like panels using the local Kyutai score. Sampling and framing
  details may differ from the published results. The quick panel overlaps
  the full split.
- **MOSNet ↑** uses the [original CNN-BLSTM weights](https://github.com/lochenchou/MOSNet)
  with a PyTorch implementation of the saved architecture, Hamming STFT
  and legacy Keras recurrent gates. **[UTMOS22 strong](https://huggingface.co/OpenVoiceOS-Model-Exports/utmos-onnx) ↑**
  is a second predictor. Both score 16 kHz speech independently of the
  reference. Check the original speech scores too. These are model
  predictions and can rank a reconstruction above the original.
- **Speaker cosine ↑** compares [WeSpeaker ResNet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM)
  embeddings of the source and reconstruction using 80 mean-centered Kaldi
  filterbanks. This measures voice preservation.
- **WER (%) ↓** uses 32 complete seeded LibriSpeech utterances (568 normalized
  words), the provided transcripts and English greedy decoding with the same
  [Whisper base](https://huggingface.co/Systran/faster-whisper-base) model
  on CPU INT8. Compare corpus WER, the percentage-point gap to original
  audio and the median per utterance. Insertions can push WER above 100%.
  Inspect `wer_*.json` for repeated words, substitutions and short utterances.
  These data evaluate English reading only.
- **Blind listening ↑** is a local MUSHRA-style comparison. Each ten-second
  trial presents a known reference, randomized codecs, a hidden reference
  and a 3.5 kHz low-pass anchor. Rate similarity from 0 to 100. Export the
  JSON before closing the page. A completed session reveals means.
  These are personal ratings until a listener study is conducted. No
  automated metric generates human answers.

### Reproduce on a new run

Use an environment with the evaluation extras and the prepared validation
data. The setup downloads pinned assets into `data/metrics` and the Whisper
cache. Keep the GPU trainer in its own process. These commands assume that
the trainer saves every 1,000 steps. Run the official reference once before
starting the watcher or reuse the completed reports.

```bash
uv sync --locked --extra dev --extra metrics
.venv/bin/python -m scripts.prepare_metrics
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
.venv/bin/python -m scripts.score_codec --kyutai --out runs/kyutai/extended \
  --tasks quality wer abx_quick listening confirmation abx_full
.venv/bin/python -m scripts.watch_metrics --run runs/NEW_RUN --until 100000
```

For a single saved EMA use `python -m scripts.score_codec --checkpoint PATH
--out runs/NEW_RUN/extended --tasks quality wer abx_quick`. Only load trusted
local training checkpoints. The current background evaluator uses isolated
optional packages in `data/metrics/packages` to avoid changing the trainer's
active environment.

## extension01 · continuing from 50k or 100k

The original checkpoints stay in `runs/B_100k`. The two pilots compare
**checkpoint and schedule together**. These results cannot isolate the effect
of checkpoint age. Both use the same data seed, 8 × 2 s crops, FP32 and
gradient clipping at 1. Each batch alternates four original and four new
utterances, independently reshuffling each pool as it runs out.

The extension uses the remaining Emilia-YODAS clips in EN-B000000 and
FR-B000000 plus part of EN-B000001. With those three archives under
`data/archives/Emilia-YODAS/{EN,FR}`, `python -m scripts.prepare_extension`
builds a separate split under `data/extension`. It keeps 100 hours as
original MP3s to save space, skips existing clip IDs, and reserves 12 English
and four French validation clips from distinct source videos excluded from
both training pools. Different source videos can still contain the same speaker.

| Trial | Pilot | Peak G / D | Pre-decay | End if selected |
|---|---|---|---|---|
| A_from_50k | 50k–55k | 4e-4 / 8e-4 | 105k | 118k |
| B_from_100k | 100k–105k | 2e-4 / 4e-4 | 155k | 168k |

B starts at 4e-5 / 8e-5 and warms up over 2,000 updates. Both schedules
reserve the last 13,000 updates for cosine decay to 10% of peak. The
`--warmup-after` offset and the absolute `--schedule-steps` horizon are
saved with the training config. The pilot endpoint, pre-decay and final
checkpoints are retained via hard links as `last.pt` rolls over.
Both pilots restart at 1,000 additional updates with the same new shuffle
and crop seeds. The schedule continues from the saved step.

The eight-hour estimate covers two 5k pilots and 63k more updates for the
winner, a total of 73k updates or 324.4 nominal audio hours. There is no
wall-clock cutoff. The final listening panel, WER, quality and ABX metrics
also run at the selected endpoint outside their usual cadence.

### Continuing from the last peak-rate update

The winner's `pre_decay_checkpoint` in `runs/extension01/selection.json`
points to either `A_from_50k/step_105000.pt` or `B_from_100k/step_155000.pt`
under `runs/extension01`. Only the winner reaches this milestone. Before
the first decay update, the trainer reopens the retained checkpoint and checks
the step, model components and peak rates of both optimizers. The file also
contains the EMA and schedule. Look for `Verified pre-decay checkpoint` in
the training log. The first lower-rate update is 105001 or 155001.

To extend the plateau later, use this file with `--resume` in a fresh output
directory and move `--schedule-steps` to the new absolute decay endpoint.
For example, another 20k peak updates followed by the same 13k decay means
setting both `--steps` and `--schedule-steps` to 138000 for A or 188000
for B. Increasing only `--steps` would immediately start the saved decay.

### Selection and monitoring

The selection score gives equal weight to STOI and (ViSQOL − 1) / 4.
Average the last three 16-clip LibriTTS-R scores, then average that value
with the 16-clip Emilia score at the pilot endpoint. The higher score earns
63,000 additional updates. WER, ABX and perceptual estimates are tracked
separately. Confirm the final checkpoint on 64 additional LibriTTS-R clips
and compare against the original 100k model before changing the phase-two codec.

The local service is `mimi-extension01.service`. Inspect
`runs/extension01/run.log`, `selection.json` after both pilots, and each
trial's `train.log` and `metrics.log`. If interrupted, after confirming the
service is stopped, resume from the project root with

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2 .venv/bin/python -u -m scripts.extend
```

This reuses completed stages and the most recent atomic checkpoint.
A manual restart reshuffles crops and does not restore the exact RNG stream.
Keep at least 4 GiB available before each save. The trainer checks free
space before writing a mixed-data checkpoint.

### Throughput on the RTX 5070 Ti

For single training jobs, `--cudnn-benchmark` tunes the convolution algorithms.
`--compile-transformers default` uses Inductor on the encoder and decoder
Transformer stacks after the EMA copy has been initialized. The quantizer
stays eager because it mutates codebooks and samples a varying number of
levels. The EMA, optimizer, teacher and validation code also stay eager.
These options keep the original dtype settings. Floating-point results can
differ across kernels, and cuDNN can choose different algorithms across runs.

Run the following on an idle GPU from the project root to compare throughput.
Each process restores the same 50k model, both optimizers and EMA in memory.
It preloads identical batches of mixed speech, resets the random seed, runs
five warmup steps and times 20 full updates with CUDA synchronization.
It writes no checkpoint. Startup, I/O, metric jobs, and validation are
excluded from the steady-state timing.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2
.venv/bin/python -m scripts.bench_step
.venv/bin/python -m scripts.bench_step --cudnn-benchmark
.venv/bin/python -m scripts.bench_step --compile-transformers default
.venv/bin/python -m scripts.bench_step --cudnn-benchmark --compile-transformers default
```

The optional `scripts.bench_compile` probe compares a single encoder Transformer
stack with eager execution, checks relative output and gradient errors, and
times one STFT discriminator scale in its two discriminator modes. On the
encoder, default compilation took 32.8 s for the first pass with backward,
then 5.64 ms per pass. Maximum autotuning without CUDA graphs took 172.8 s,
then 5.36 ms. That marginal difference would save only about 30 s across
55,000 steps even if both stacks gained equally.

The six matched runs used PyTorch 2.16.0+cu132 on the RTX 5070 Ti.
Median times for the 20 timed updates are below. The sampled codebook
counts matched at all 25 steps including warmup. The benchmark measures
throughput and finite gradients. It does not establish convergence.

| Settings | ms/update | Peak allocated GiB |
|---|---:|---:|
| Original | 571.6 | 8.42 |
| Compile Transformers, default | 566.2 | 8.42 |
| Channels-last discriminator weights | 571.9 | 8.42 |
| cuDNN benchmark | 379.8 | 8.63 |
| cuDNN benchmark + default compilation | 373.2 | 8.63 |
| Both + channels-last discriminator weights | 373.5 | 8.63 |

Both pilots and the winner use `--cudnn-benchmark --compile-transformers default`.
The original 300-update trial was set aside before the first checkpoint.
Its logs and the timing results are under `runs/extension01/speed/`.
The ratio of median step times implies 1.53× throughput and about three
hours saved on 55,000 updates before startup and evaluation costs.
