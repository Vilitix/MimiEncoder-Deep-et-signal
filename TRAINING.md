# Mimi training and evaluation

## Local run

The training root is `data/train`. Keep the held-out LibriTTS-R development
split under `data/val`. The loader searches both roots recursively for WAV and
FLAC files. Do not mix development audio or generated samples into training.

For a short run, start with the following command and
choose a new output directory for each experiment.

```bash
uv sync --locked --extra dev
uv run --extra dev python -m scripts.train \
  --data data/train --val-data data/val --out runs/debug01 \
  --batch-size 8 --segment-seconds 2 --grad-clip 1 \
  --steps 1000 --log-every 20 --save-every 500 \
  --val-every 250 --val-clips 16 --tensorboard 6006
```

Open [local TensorBoard](http://127.0.0.1:6006/) during training. After exit,
use `uv run --extra dev tensorboard --logdir runs --host 127.0.0.1 --port 6006`.
The last checkpoint is `last.pt`. To continue a run, pass its path via
`--resume`, keep the same output directory, data, validation settings and
teacher layer, and increase `--steps` to the new total.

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
