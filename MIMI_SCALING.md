# Mimi training compute and scaling

Local measurements from 27 December 2026 · `B_100k` · code revision `20a33ae`

**Our RTX 5070 Ti processes 27.1 seconds of input per second of wall time.**
At this rate, 48 hours buys about **1,302 nominal audio hours**. Kyutai's
published Mimi recipe processes **3,840 times** the audio of our 100k run.
The gap comes from 96 times more audio per update and 40 times more updates.
The most useful next experiment is to profile one update, then benchmark
mixed precision and larger physical batches with the same audio and losses.

## What Kyutai reported

| Quantity | Our 100k run | Published Mimi recipe |
|---|---:|---:|
| Examples per optimizer update | 8 | 128 |
| Seconds per example | 2 | 12 |
| Audio seconds per update | 16 | 1,536 |
| Optimizer updates | 100,000 | 4,000,000 |
| Nominal audio hours processed | 444.44 | 1,706,666.67 |

Multiply the first two rows by the update count and divide by 3,600.
The [Moshi paper, §3.3, p. 11](https://arxiv.org/pdf/2410.00037#page=11)
gives Mimi's recipe. The [seven million hours in §4.2](https://arxiv.org/pdf/2410.00037#page=18)
describe the available audio collection. Neither figure tells us how many
distinct seconds the codec actually saw. Repeated crops count toward training
exposure. The 50% quantization bypass still processes the entire batch.

### The cluster, the final run and the research budget

[Scaleway](https://labs.scaleway.com/en/moshi/) reports that the Nabu2023
cluster used for Moshi had **1,016 H100s**. The [compute study by López-Rauhut
et al., §§3–4](https://arxiv.org/pdf/2604.11154#page=5) identifies Mimi as
the tokenizer and describes the project hardware. We can narrow the estimate
to one job using the study's [log definitions](https://github.com/marta-lopez-rauhut/gen-ai-footprint/blob/105cf02563058063d340b55392e0e6dac0383967/README.md#L45-L75)
and [entry 1856](https://github.com/marta-lopez-rauhut/gen-ai-footprint/blob/105cf02563058063d340b55392e0e6dac0383967/data/moshi_logs.jsonl#L1857).
It is the only tokenizer entry tagged `final_run`. The log reports **16 GPUs**
and durations in days.

| Activity in entry 1856 | Logged hours | GPU-hours at 16 GPUs |
|---|---:|---:|
| Optimization | 103.28 | 1,652.43 |
| Validation | 2.64 | 42.18 |
| Evaluation | 4.10 | 65.58 |
| Sample generation | 0.08 | 1.22 |
| **Total from unrounded values** | **110.09** | **1,761.41** |

Across **820 tokenizer entries** (phase A), the total is **187,322 GPU-hours**,
including the final job and 38 debug runs. The study puts failed jobs into
phase Z, so the phase A sum excludes those failures. The final job accounts
for 0.94% of the phase A total, consistent with [Table 1](https://arxiv.org/pdf/2604.11154#page=10).
The [released Kyutai checkpoint](https://huggingface.co/kyutai/mimi) is our
quality reference. The log does not identify a checkpoint revision.

### Why the apparent 38× per GPU needs caution

If entry 1856 covered all four million updates at the stated global batch,
it would imply **93 ms per update** and **1,033 audio seconds per GPU-second**.
Dividing by our 27.1 gives 38.1×. The public log contains no step count, batch
shape, precision or resume history. Our timing also includes regular validation
and saves. The two sources cannot establish a hardware speedup or tell us how
much faster our code would run on an H100.

For capacity planning, multiply **GPU count × per-GPU throughput ratio ×
parallel efficiency × elapsed-time ratio**. At a hypothetical 4× per H100
with perfect scaling, 100 H100s process 400× our volume in equal time, or
80× in one fifth of the time. Reaching 3,840× would take 9.6 times our
16.39-hour run, about 6.6 days. This is a sensitivity calculation. A global
batch of 128 also leaves little work per GPU on 100 devices.

## What limits this implementation

### Measurements on the RTX 5070 Ti

The [trainer](scripts/train.py) logs to `runs/B_100k/tb`. Between updates
53,000 and 63,000, TensorBoard recorded 5,900.07 seconds for 10,000 updates.
This window stays inside one training process and excludes the 50k restart
and separate confirmation pass. It includes the regular 500-step validation
and 1,000-step checkpoint cadence. The 100k runtime is a projection for one
training trajectory, excluding the hyperparameter search.

| Observation | Result | Implication |
|---|---:|---|
| Mean wall time per update | 0.5900 s | 16.39 hours per 100k updates |
| 480 ordinary logging intervals | 0.5668 s/update | Approximate baseline between evaluations |
| 20 intervals immediately after validation boundaries | 1.1469 s/update | Extra elapsed time accounts for about 3.9% of the window |
| Peak PyTorch allocation in the window | 8.38 GiB | Test a larger batch in a separate run |
| Device memory used in ten 1-second samples | 9,825 of 16,303 MiB | About 6.3 GiB free during this sample |
| GPU utilization in those samples | 96–100% | The GPU stayed busy. Kernel efficiency remains unknown. |

Intervals contain 20 updates. The trainer resets its timer **before** saving
and evaluating, so that work appears in the next interval. The 3.9% estimate
is the difference between the overall and ordinary means divided by the
overall mean. It includes other work correlated with those boundaries.
Removing that entire excess would improve throughput by only about 4%.
The device samples came from `nvidia-smi` at 16:06:28–37 CET, separately
from the TensorBoard window.

### Longer crops would waste compute with our current data

The [loader](mimi/data.py) samples each eligible file once per shuffled
pass, chooses a random crop and pads short files with zeros. We inspected
all 47,917 eligible files in `data/train`, totaling 98.24 hours. For a crop
of length T, the expected padding fraction is the mean of
`max(0, T - file_seconds) / T` across those files.

| Crop | Files shorter than crop | Expected padding |
|---|---:|---:|
| 2 s | 4,888 | 2.58% |
| 4 s | 14,705 | 11.65% |
| 8 s | 30,841 | 30.23% |
| 12 s | 39,741 | 45.12% |

At 100k updates we expect **about 433 hours of source audio** inside 444
nominal hours, including repeated speech. The nominal volume is 4.52 times
the corpus duration. The loader makes about 16.7 passes over the file list
because it takes only one crop per file per pass. Long recordings receive
less coverage per second than short ones.

For longer context, benchmark 4 × 4 s against 8 × 2 s on the same recordings
that are at least four seconds long. For 12 s, collect longer continuous
recordings or sample from length buckets. Track source seconds excluding
padding and the language mix. Filtering to long files changes that mix.
When adding data, rotate shards within the storage budget and preserve a
fixed validation split.

### Where to profile before spending more

The following are code observations and proposed experiments. We have no
per-kernel trace yet, so the order is a testing priority.

| Priority | Evidence in this repository | Test |
|---|---|---|
| 1. Precision and batch size | [Training](scripts/train.py) runs in FP32 without autocast. The physical batch contains eight clips. | Compare FP32 and [BF16 autocast](https://docs.pytorch.org/docs/2.9/amp.html) at batch 8, then try 12 and 16 if memory permits. Keep distance calculations, codebook statistics, STFTs and sensitive reductions in FP32 initially. |
| 2. CPU waits | The trainer reads losses and gradient norms into Python and calls `unique()` per active codebook every update. [Codebook maintenance](mimi/quantization/codebook.py) converts device values to Python booleans and integers. | Trace synchronization. Defer purely diagnostic reads to logging boundaries. Keep non-finite checks and codebook updates intact. Measure data-loader wait separately. |
| 3. Teacher and discriminator | [WavLM](mimi/losses/distillation.py) runs on every crop. The [five-scale discriminator](mimi/losses/discriminator.py) runs four times per update, twice before and twice after its optimizer step. | Time each block. Test lower precision for the frozen teacher first. Reusing pre-update discriminator features for the generator changes its objective. |
| 4. Attention and launch overhead | [Attention](mimi/modules/transformer.py) builds explicit score matrices and masks. At 25 Hz the sequence grows from 50 to 300 frames with 2 to 12 s crops, making each dense score matrix 36× larger. | Benchmark [PyTorch SDPA](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html) while preserving the local causal mask beyond 250 frames. Test compilation on fixed-shape blocks and fused AdamW separately. |
| 5. More GPUs | [Quantizer](mimi/quantization/rvq.py) dropout changes active levels. Codebook counts and sums are local buffers. [DDP](https://docs.pytorch.org/docs/2.9/generated/torch.nn.parallel.DistributedDataParallel.html) synchronizes gradients, which leaves this state update unresolved. | Shard input, coordinate active levels, reduce assignment counts and sums before EMA, and synchronize initialization and dead-code replacement. Verify codebook equality across ranks before scaling out. |

**Accumulation has a measurable trade-off.** At 111.11 nominal hours in
`search01`, the 16 s and 32 s candidates scored 0.6913 and 0.6794 on the
[selection metric](TRAINING.md#search01--learning-rates-accumulation-and-the-kyutai-reference).
With accumulation, the trainer replays the generator forward for each
microbatch. Doubling accumulation halves the number of optimizer updates
at fixed audio exposure. The single-seed result favors keeping 16 s as the control.

**Storage constrains caching.** Pooled teacher features alone would occupy
about 8.43 GiB for one pass over the corpus at 12.5 Hz, 1,024 values per frame
and two bytes per value. The machine had about 7 GiB free at measurement time.
A full recording also gives the non-causal teacher different context from a
random two-second crop. Test a bounded cache of exact crops only if profiling
justifies it. Reserve room for the 1.31 GB training checkpoint and its temporary
replacement.

## Next benchmark and decision

1. After the current run, use a separate output directory and resume the
   same checkpoint for every comparison. Hold data order, teacher, learning
   rates and dropout settings fixed. Time 100 warmup updates followed by
   500 measured updates per variant, repeated three times. Record startup
   and compilation separately.
2. Measure audio seconds per wall second, unpadded seconds per wall second,
   peak VRAM and milliseconds per block. Use [CUDA events or synchronized
   timing](https://docs.pytorch.org/docs/2.9/notes/cuda.html#asynchronous-execution)
   and capture a short profiler trace. Include the usual saves and validation
   in a separate end-to-end timing.
3. Confirm the fastest stable variant at equal audio exposure on the same
   held-out clips. Check STOI, ViSQOL, WER, semantic ABX, codebook usage and
   listening samples. Compare changes against baseline variation. A timing
   test alone cannot establish equal model quality.
4. Rent only after measuring the same workload on the candidate GPU. Compare
   usable audio hours per euro including setup and data transfer. To process
   2,600 nominal hours in 48 hours requires 54.2 audio seconds per second,
   approximately double today's rate. We have yet to demonstrate that speed.

## Reproduce the public compute totals

This standard-library calculation uses the study's pinned revision and
matches its [GPU-hour conversion](https://github.com/marta-lopez-rauhut/gen-ai-footprint/blob/105cf02563058063d340b55392e0e6dac0383967/src/section3.py#L26-L35).

```python
import json
from urllib.request import urlopen

rev = "105cf02563058063d340b55392e0e6dac0383967"
url = f"https://raw.githubusercontent.com/marta-lopez-rauhut/gen-ai-footprint/{rev}/data/moshi_logs.jsonl"
with urlopen(url, timeout=30) as data:
    rows = [r for line in data if (r := json.loads(line))["phase"] == "A"]
final, = [r for r in rows if "final_run" in r["tags"].split(", ")]

def gpu_hours(row):
    return 24 * row["gpus"] * sum(row["durations"].values())

print(final["id"], final["gpus"], round(gpu_hours(final), 2))  # 1856 16 1761.41
print(len(rows), round(sum(map(gpu_hours, rows)), 2))         # 820 187322.23
```

## Reproduce the local measurements

Run this from the repository root with the training environment. The
TensorBoard files and audio live outside version control. For another
run, choose two logged steps within one uninterrupted process and adjust
the batch duration and logging cadence.

```python
from statistics import mean
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from mimi.data import AudioCropDataset

tb = EventAccumulator("runs/B_100k/tb", size_guidance={"scalars": 0}).Reload()
events = {e.step: e for e in tb.Scalars("performance/seconds_per_step")}
start, end = 53000, 63000
seconds = (events[end].wall_time - events[start].wall_time) / (end - start)
ordinary = [e.value for n, e in events.items() if start < n <= end and n % 500 != 20]
print("seconds per update", seconds, "audio seconds per second", 16 / seconds)
print("estimated periodic overhead (%)", 100 * (1 - mean(ordinary) / seconds))

files = AudioCropDataset("data/train", segment_seconds=2).files
lengths = [frames / sr for _, frames, sr in files]
for crop in (2, 4, 8, 12):
    padding = mean(max(0, crop - length) / crop for length in lengths)
    print("crop (s)", crop, "padding (%)", round(100 * padding, 2))
```
