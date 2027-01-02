"""Time complete FP32 optimizer updates on a private GPU copy of the training checkpoint."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch

from scripts import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    train.add_speed_options(parser)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/B_100k/step_50000.pt"))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--crop-seconds", type=int, choices=(2, 4, 8),
                        help="split the same two 8 s recordings into 16 s of crops per update")
    args = parser.parse_args()
    torch.manual_seed(20261230)
    random.seed(20261230)
    checkpoint = torch.load(args.checkpoint, weights_only=False, mmap=True, map_location="cpu")
    cfg = checkpoint["cfg"]
    t = cfg.train
    if t.accum_steps != 1 or t.batch_size != 8:
        parser.error("Expected extension01 batch settings")
    model = train.MimiModel(cfg).cuda()
    disc = train.MultiScaleSTFTDiscriminator(cfg.discriminator).cuda()
    head = train.DistillationHead(cfg.seanet.dimension, 1024).cuda()
    teacher = train.WavLMTeacher().cuda()
    g, d = train.build_optimizers(model, head, disc, cfg)
    ema = train.WeightEMA(model, t.ema_decay)
    for k, module in (("model", model), ("disc", disc), ("head", head), ("ema", ema.model)):
        module.load_state_dict(checkpoint[k])
    # Optimizer state may still share CPU checkpoint storage, never save it.
    g.load_state_dict(checkpoint["opt_g"])
    d.load_state_dict(checkpoint["opt_d"])
    step = checkpoint["step"]
    del checkpoint
    train.configure_speed(args, model, disc)
    # Fixed pairs of original and new training clips, prepared outside timed regions.
    pools = [sorted(p for p in Path(root).rglob("*") if p.suffix in (".mp3", ".wav", ".flac"))
             for root in ("data/train", "data/extension/train")]
    if args.crop_seconds:
        t.segment_seconds = args.crop_seconds
        t.batch_size = 16 // args.crop_seconds
    frames = round(t.segment_seconds * cfg.sample_rate)
    source_frames = 8 * cfg.sample_rate if args.crop_seconds else frames
    per_pool = 1 if args.crop_seconds else 4
    clips = []
    for pool in pools:
        random.shuffle(pool)
        group = []
        for path in pool:
            wav, sr = train.sf.read(path, dtype="float32", always_2d=True)
            if sr == cfg.sample_rate and len(wav) >= source_frames:
                group.append(torch.from_numpy(wav[:source_frames].mean(axis=1)))
            if len(group) == per_pool * (args.warmup + args.iterations):
                break
        clips.append(torch.stack(group))
    batches = torch.stack(clips, 1).view(-1, t.batch_size, 1, frames).cuda()
    counts = torch.zeros(cfg.quantizer.n_q, cfg.quantizer.bins, dtype=torch.long, device="cuda")
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    times, losses, bandwidths = [], [], []
    for i, batch in enumerate(batches):
        start = time.perf_counter()
        train.set_learning_rates(g, d, cfg, step + i + 1)
        logs = train.train_step(batch, model, head, teacher, disc, g, d, cfg, 1., counts)
        ema.update(model)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        losses.append({k: logs[k] for k in ("g", "d", "distill", "grad_norm/g", "grad_norm/d")})
        bandwidths.append(logs["bandwidth_kbps"])
        if i == 0:
            print("First step", times[0], losses[0], flush=True)
    measured = times[args.warmup:]
    assert len(measured) == args.iterations
    print(json.dumps(dict(options=vars(args), warmup_s=sum(times[:args.warmup]),
                          median_s=statistics.median(measured), mean_s=statistics.mean(measured),
                          peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                          peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                          steps_s=times, bandwidths=bandwidths, losses=losses), default=str, allow_nan=False))


if __name__ == "__main__":
    main()
