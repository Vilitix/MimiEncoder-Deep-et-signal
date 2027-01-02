"""Step 12 — Training loop.

One step:
    out = model(wav)                                    # generator forward
    # --- discriminator update ---
    logits_r, _ = disc(wav)
    logits_f, _ = disc(out.wav_hat.detach())
    L_D = discriminator_hinge_loss(logits_r, logits_f)  -> opt_d step
    # --- generator update ---
    logits_f, fm_f = disc(out.wav_hat)
    _, fm_r = disc(wav)  (detached / no_grad)
    L_G = adv_w * generator_hinge_loss(logits_f)
        + feat_w * feature_matching_loss(fm_r, fm_f)
        + commit_w * out.commit_loss
        + distill_w * cosine_distillation_loss(head(out.semantic_latent), teacher(wav))
        + asr_w * recognition_loss(wav, out.wav_hat)  # optional
    -> opt_g step  (model + distillation head)
    ema.update(model)

TODOs / decisions:
  - AdamW, lr 8e-4, betas (0.5, 0.9); weight decay 5e-2 ONLY on Transformer params
    (build two param groups).
  - Weight EMA with decay 0.99 (torch.optim.swa_utils.AveragedModel or your own).
  - D updated every step. Optional linear warmup, stable peak and cosine decay (WSD).
    Defaults reproduce the constant-rate baseline.
  - Gradient clipping? Mixed precision (bf16)? DDP? (codebook EMA needs all_reduce under DDP)
    CHOICE here: optional clipping (--grad-clip, off by default), fp32, single GPU.
  - Logging: losses, gradient norms, usage per level, bandwidth and fixed audio samples.
  - Validation: compare EMA checkpoints at full bitrate on fixed held-out crops.
"""

import argparse
import copy
import itertools
import math
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import soundfile as sf
import torch
from torch.utils.data import DataLoader

from mimi import MimiConfig, MimiModel
from mimi.data import AudioCropDataset, balanced_indices
from mimi.evaluation import CodecValidation, codebook_stats
from mimi.losses import (
    DistillationHead,
    MultiScaleSTFTDiscriminator,
    WavLMTeacher,
    cosine_distillation_loss,
    discriminator_hinge_loss,
    feature_matching_loss,
    generator_hinge_loss,
)
from mimi.losses.adversarial import l1_waveform_loss, multi_scale_mel_loss
from mimi.losses.asr import RecognitionLoss


def build_optimizers(model: torch.nn.Module, head: torch.nn.Module, disc: torch.nn.Module, cfg: MimiConfig):
    """Return (opt_g, opt_d). Weight decay only on Transformer parameters."""
    t = cfg.train
    transformer_params = (list(model.encoder_transformer.parameters()) + list(model.decoder_transformer.parameters()))
    transformer_ids = {id(p) for p in transformer_params}
    other_params = [p for p in model.parameters() if id(p) not in transformer_ids]
    other_params += list(head.parameters())  # the distillation head is trained with the generator

    opt_g = torch.optim.AdamW(
        [
            {"params": transformer_params, "weight_decay": t.weight_decay},  # 5e-2, paper §3.3.1
            {"params": other_params, "weight_decay": 0.0},
        ],
        lr=t.lr,
        betas=t.betas,
    )
    # CHOICE, TODO(verify): same betas as the generator, no weight decay. NOT IN PAPER.
    opt_d = torch.optim.AdamW(disc.parameters(), lr=t.disc_lr, betas=t.betas, weight_decay=0.0)
    return opt_g, opt_d


def set_learning_rates(opt_g, opt_d, cfg: MimiConfig, update: int):
    """Use the global update and saved config so resume never restarts warmup."""
    factor = cfg.train.lr_factor(update)
    rates = {"lr/g": cfg.train.lr * factor, "lr/d": cfg.train.disc_lr * factor}
    for opt, rate in ((opt_g, rates["lr/g"]), (opt_d, rates["lr/d"])):
        for group in opt.param_groups:
            group["lr"] = rate
    return rates


class WeightEMA:
    """Exponential moving average of the model weights, used for evaluation (paper: decay 0.99).

    Parameters are averaged; buffers (codebooks, k-means flag) are copied as they are, because
    the codebooks already are EMAs and `initialized` is a bool.
    """

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for p_ema, p in zip(self.model.parameters(), model.parameters()):
            p_ema.lerp_(p.detach(), 1 - self.decay)
        for b_ema, b in zip(self.model.buffers(), model.buffers()):
            b_ema.copy_(b)


def _clip(params, max_norm: float | None) -> float:
    """Measure the pre-clip norm and stop before applying non-finite gradients."""
    limit = float("inf") if max_norm is None else max_norm
    return float(torch.nn.utils.clip_grad_norm_(params, limit, error_if_nonfinite=True))


@torch.no_grad()
def _codebook_usage(codes: torch.Tensor, bins: int) -> list[float]:
    """Fraction of the codebook used in this batch, per level. codes: [B, n_q, T]"""
    return [codes[:, i].unique().numel() / bins for i in range(codes.shape[1])]


def train_step(batch, model, head, teacher, disc, opt_g, opt_d, cfg: MimiConfig,
               grad_clip: float | None = None, counts: torch.Tensor | None = None,
               asr: RecognitionLoss | None = None) -> dict[str, float]:
    """Average microbatch gradients before clipping each optimizer once."""
    if cfg.loss.asr_weight and asr is None:
        raise ValueError("A positive ASR weight requires a recognizer")
    batches = (batch,) if isinstance(batch, torch.Tensor) else batch
    n = len(batches)
    model.train()
    disc.train()
    head.train()
    opt_d.zero_grad(set_to_none=True)
    opt_g.zero_grad(set_to_none=True)

    def backward_d(wav, fake):
        real_logits, _ = disc(wav)
        fake_logits, _ = disc(fake.detach())
        loss = discriminator_hinge_loss(real_logits, fake_logits)
        (loss / n).backward()
        return loss.item() / n

    if n == 1:
        out = model(batches[0])
        loss_d = backward_d(batches[0], out.wav_hat)
    else:
        # Replay the same crops, dropout masks and transient codebook updates for G
        # after D steps. This avoids keeping n generator graphs in GPU memory.
        device = batches[0].device
        devices = [device.index] if device.type == "cuda" else []
        buffers = [(buf, buf.clone()) for buf in model.quantizer.buffers()]
        with torch.random.fork_rng(devices=devices):
            loss_d = 0.
            for wav in batches:
                with torch.no_grad():
                    fake = model(wav).wav_hat
                loss_d += backward_d(wav, fake)
        for buf, snapshot in buffers:
            buf.copy_(snapshot)

    norm_d = _clip(disc.parameters(), grad_clip)
    opt_d.step()
    logs = {}
    for wav in batches:
        result = backward_g(wav, out if n == 1 else model(wav), head, teacher, disc, cfg, counts, n, asr)
        for key, value in result.items():
            logs[key] = logs.get(key, 0.) + value / n
    params = [p for group in opt_g.param_groups for p in group["params"]]
    norm_g = _clip(params, grad_clip)
    opt_g.step()
    logs.update({"grad_norm/g": norm_g, "grad_norm/d": norm_d, "d": loss_d})
    return logs


def backward_g(wav, out, head, teacher, disc, cfg, counts, n, asr=None):
    lw = cfg.loss
    # --- generator update ---
    # D's weights are frozen for this step: gradient flows THROUGH D into wav_hat, not into D.
    disc.requires_grad_(False)
    logits_f, fm_f = disc(out.wav_hat)
    with torch.no_grad():
        _, fm_r = disc(wav)  # real feature maps are targets
    disc.requires_grad_(True)

    loss_adv = generator_hinge_loss(logits_f)
    loss_feat = feature_matching_loss(fm_r, fm_f)
    loss_commit = out.commit_loss
    loss_g = lw.adv_weight * loss_adv + lw.feat_weight * loss_feat + lw.commit_weight * loss_commit

    logs = {}
    if teacher is not None:
        target = teacher(wav)
        loss_distill = cosine_distillation_loss(head(out.semantic_latent), target)
        loss_g = loss_g + lw.distill_weight * loss_distill
        logs["distill"] = loss_distill.item()

    if lw.asr_weight:
        loss_asr = asr(wav, out.wav_hat)
        if not torch.isfinite(loss_asr):
            raise FloatingPointError("Non-finite ASR loss")
        weighted = lw.asr_weight * loss_asr
        loss_g = loss_g + weighted
        logs.update(asr_ctc=loss_asr.item(), asr_weighted=weighted.item())

    if lw.use_reconstruction_losses:  # ablation only: the paper trains without them
        loss_l1 = l1_waveform_loss(wav, out.wav_hat)
        loss_mel = multi_scale_mel_loss(wav, out.wav_hat, cfg.sample_rate)
        loss_g = loss_g + loss_l1 + loss_mel  # CHOICE, TODO(verify): unit weights
        logs["l1"] = loss_l1.item()
        logs["mel"] = loss_mel.item()

    (loss_g / n).backward()
    logs.update({
        "g": loss_g.item(),
        "adv": loss_adv.item(),
        "feat": loss_feat.item(),
        "commit": loss_commit.item(),
        "bandwidth_kbps": float(out.bandwidth) if out.bandwidth is not None else float("nan"),
    })
    if counts is not None:
        indices = out.codes.transpose(0, 1).flatten(1)
        counts[:indices.size(0)].scatter_add_(1, indices, torch.ones_like(indices))
    for i, u in enumerate(_codebook_usage(out.codes, cfg.quantizer.bins)):
        logs[f"usage/q{i}"] = u
    return logs


def save_checkpoint(path: Path, step: int, model, ema, head, disc, opt_g, opt_d, cfg: MimiConfig) -> None:
    """Everything needed to resume, EXCEPT the frozen WavLM teacher (reloadable with from_pretrained)."""
    temp = path.with_suffix(".pt.tmp")
    torch.save({
        "step": step,
        "cfg": cfg,
        "model": model.state_dict(),
        "ema": ema.model.state_dict(),
        "head": head.state_dict(),
        "disc": disc.state_dict(),
        "opt_g": opt_g.state_dict(),
        "opt_d": opt_d.state_dict(),
    }, temp)
    temp.replace(path)


@torch.no_grad()
def save_audio_samples(out_dir: Path, step: int, ema_model, wav: torch.Tensor, sample_rate: int, n: int = 2, writer=None) -> None:
    """Encode/decode a few clips with the EMA model (all 8 codebooks) and write real + reconstruction."""
    wav = wav[:n]
    wav_hat = ema_model.decode(ema_model.encode(wav))[..., : wav.shape[-1]]
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(wav.shape[0]):
        for name, audio in (("real", wav), ("recon", wav_hat)):
            clip = audio[i].detach().cpu().clamp(-1, 1)
            sf.write(out_dir / f"step{step:07d}_{i}_{name}.wav", clip[0].numpy(), sample_rate)
            if writer is not None:
                writer.add_audio(f"audio/{i}/{name}", clip, step, sample_rate=sample_rate)


def training_writer(log_dir: Path, port: int | None, step: int):
    """Write events when available, optionally serving them for the life of this process."""
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        if port is not None:
            raise RuntimeError("TensorBoard unavailable. Run uv sync --extra dev") from exc
        return nullcontext()

    if port is not None:
        from tensorboard import program

        server = program.TensorBoard()
        server.configure(argv=["tensorboard", "--logdir", str(log_dir), "--host", "127.0.0.1",
                               "--port", str(port), "--reload_interval", "5"])
        print(f"TensorBoard {server.launch()}", flush=True)
    return SummaryWriter(log_dir, purge_step=step + 1 if step else None, flush_secs=5)


def add_speed_options(parser):
    parser.add_argument("--compile-transformers", choices=("default", "max-autotune-no-cudagraphs"),
                        help="compile only the two fixed-shape Transformer stacks with Inductor")
    parser.add_argument("--cudnn-benchmark", action="store_true", help="autotune cuDNN convolutions")
    parser.add_argument("--disc-channels-last", action="store_true", help="use channels-last Conv2d weights")


def configure_speed(args, model, disc):
    # Called after creating the eager EMA. In-place compilation preserves state_dict keys.
    if args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
    if args.disc_channels_last:
        disc.to(memory_format=torch.channels_last)
    if args.compile_transformers:
        for stack in (model.encoder_transformer, model.decoder_transformer):
            stack.compile(fullgraph=True, dynamic=False, mode=args.compile_transformers)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser()
    add_speed_options(parser)
    parser.add_argument("--data", required=True)
    parser.add_argument("--mix-data", help="alternate original crops with crops from a second WAV/FLAC/MP3 root")
    parser.add_argument("--val-data", help="held-out WAV/FLAC directory for fixed-rate validation")
    parser.add_argument("--val-every", type=int, default=1000, help="steps between validations")
    parser.add_argument("--val-clips", type=int, default=64, help="maximum number of fixed 4-second crops")
    parser.add_argument("--out", default="runs/mimi")
    parser.add_argument("--accum-steps", type=int, help="microbatches per D/G update (default 1)")
    parser.add_argument("--data-seed", type=int, help="independent shuffle and worker seed for matched trials")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--segment-seconds", type=float, default=None)
    parser.add_argument("--min-train-seconds", type=float, default=1.,
                        help="minimum file length in both training pools, independent of crop length")
    parser.add_argument("--steps", type=int, default=None, help="default: cfg.train.num_steps (4M)")
    parser.add_argument("--max-minutes", type=float, help="stop after this many minutes, then save and validate")
    parser.add_argument("--lr", type=float, help="generator peak LR")
    parser.add_argument("--disc-lr", type=float, help="discriminator peak LR")
    parser.add_argument("--warmup-steps", type=int, help="linear warmup updates (default 0)")
    parser.add_argument("--warmup-after", type=int, help="global update immediately before warmup starts")
    parser.add_argument("--warmup-start-factor", type=float, help="initial fraction of each peak LR (default 0.01)")
    parser.add_argument("--decay-steps", type=int, help="final cosine decay updates for WSD (default 0)")
    parser.add_argument("--min-lr-factor", type=float, help="final fraction of each peak LR (default 0.1)")
    parser.add_argument("--schedule-steps", type=int, help="last update of decay (defaults to --steps on a new run)")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--tensorboard", nargs="?", const=6006, type=int, metavar="PORT",
                        help="serve the dashboard on 127.0.0.1 during training (default port 6006)")
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--keep-step", type=int, action="append", default=[],
                        help="also retain this update when last.pt is replaced (repeatable)")
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--no-distill", action="store_true", help="skip WavLM (quick tests, ablation)")
    parser.add_argument("--asr-weight", type=float, help="English CTC loss weight (default 0, inherited on resume)")
    parser.add_argument("--asr-model", default="data/metrics/asr_ctc", help="local wav2vec2-base-960h directory")
    parser.add_argument("--wavlm-layer", type=int, default=None, help="WavLM hidden layer; default: last")
    parser.add_argument("--resume", default=None, help="checkpoint to resume from")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    deadline = math.inf
    if args.max_minutes is not None:
        if not math.isfinite(args.max_minutes) or args.max_minutes <= 0:
            parser.error("--max-minutes must be finite and positive")
        deadline = started + 60 * args.max_minutes

    if args.tensorboard is not None and not 0 <= args.tensorboard <= 65535:
        parser.error("TensorBoard port must be in 0..65535")
    if args.grad_clip is not None and (not math.isfinite(args.grad_clip) or args.grad_clip <= 0):
        parser.error("--grad-clip must be finite and positive")
    if not math.isfinite(args.min_train_seconds) or args.min_train_seconds <= 0:
        parser.error("--min-train-seconds must be finite and positive")
    if args.log_every <= 0 or args.save_every <= 0:
        parser.error("Logging and checkpoint intervals must be positive")

    if args.val_every <= 0 or args.val_clips <= 0:
        parser.error("Validation interval and clip count must be positive")
    roots = [Path(p).resolve() for p in (args.data, args.mix_data, args.val_data) if p]
    if any(a.is_relative_to(b) or b.is_relative_to(a) for a, b in itertools.combinations(roots, 2)):
        parser.error("Use separate, non-overlapping training and validation directories")

    torch.manual_seed(args.seed)
    ckpt = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    cfg = ckpt["cfg"] if ckpt is not None else MimiConfig()
    if args.asr_weight is not None:
        cfg.loss.asr_weight = args.asr_weight
    if not math.isfinite(cfg.loss.asr_weight) or cfg.loss.asr_weight < 0:
        parser.error("--asr-weight must be finite and nonnegative")
    for key in ("accum_steps", "batch_size", "segment_seconds", "lr", "disc_lr", "warmup_steps",
                "warmup_after", "warmup_start_factor", "decay_steps", "min_lr_factor", "schedule_steps"):
        if getattr(args, key) is not None:
            setattr(cfg.train, key, getattr(args, key))
    if args.steps is not None:
        cfg.train.num_steps = args.steps
    try:
        cfg.train.validate_schedule()
    except ValueError as exc:
        parser.error(str(exc))
    t = cfg.train
    if t.warmup_after > (ckpt["step"] if ckpt else 0):
        parser.error("--warmup-after cannot exceed the resumed step")
    if t.accum_steps < 1:
        parser.error("--accum-steps must be positive")
    print(f"Peak LR G={t.lr:g} D={t.disc_lr:g}, warmup={t.warmup_steps} after {t.warmup_after}, "
          f"decay={t.decay_steps}, decay end={t.schedule_steps if t.decay_steps else 'off'}")
    device = torch.device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- data ---
    dataset = AudioCropDataset(args.data, cfg.sample_rate, t.segment_seconds, min_seconds=args.min_train_seconds)
    sampler = None
    if args.mix_data:
        extra = AudioCropDataset(args.mix_data, cfg.sample_rate, t.segment_seconds,
                                 extensions=(".wav", ".flac", ".mp3"), min_seconds=args.min_train_seconds)
        print(f"Mixing {len(dataset)} original and {len(extra)} additional files at 50:50")
        sampler = balanced_indices(len(dataset), len(extra), args.data_seed if args.data_seed is not None else args.seed)
        dataset = dataset + extra
    loader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        generator=torch.Generator().manual_seed(args.data_seed) if args.data_seed is not None else None,
        drop_last=len(dataset) >= cfg.train.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    print(f"{len(dataset)} files, batch {cfg.train.batch_size} x {cfg.train.segment_seconds}s, accum {t.accum_steps}, device {device}")

    validation = CodecValidation(Path(args.val_data).resolve(), cfg, args.val_clips) if args.val_data else None
    counts = torch.zeros(cfg.quantizer.n_q, cfg.quantizer.bins, dtype=torch.long, device=device)

    # --- models ---
    model = MimiModel(cfg).to(device)
    head = DistillationHead(cfg.seanet.dimension, 1024).to(device)
    disc = MultiScaleSTFTDiscriminator(cfg.discriminator).to(device)
    teacher = None if args.no_distill else WavLMTeacher(layer=args.wavlm_layer).to(device)
    opt_g, opt_d = build_optimizers(model, head, disc, cfg)

    step = 0
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        head.load_state_dict(ckpt["head"])
        disc.load_state_dict(ckpt["disc"])
        opt_g.load_state_dict(ckpt["opt_g"])
        opt_d.load_state_dict(ckpt["opt_d"])
        step = ckpt["step"]
    ema = WeightEMA(model, cfg.train.ema_decay)
    if ckpt is not None:
        ema.model.load_state_dict(ckpt["ema"])
        del ckpt
    configure_speed(args, model, disc)
    asr = None
    if cfg.loss.asr_weight:
        # Preserve the control's random stream during CPU model initialization.
        with torch.random.fork_rng(devices=[]):
            asr = RecognitionLoss.from_local(args.asr_model, cfg.sample_rate).eval().to(device)
        print(f"Frozen English ASR {args.asr_model}, CTC weight {cfg.loss.asr_weight}")

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Mimi {n_params:.1f}M params, discriminator {sum(p.numel() for p in disc.parameters()) / 1e6:.2f}M")

    batches = itertools.chain.from_iterable(itertools.repeat(loader))
    preview = None
    with training_writer(out_dir / "tb", args.tensorboard, step) as writer:
        last_log = step
        t0 = time.monotonic()
        clipped = {"g": 0, "d": 0}
        while step < cfg.train.num_steps:
            microbatches = [next(batches).to(device, non_blocking=True) for _ in range(t.accum_steps)]
            if validation is None and preview is None:
                preview = microbatches[0][:2].clone()  # compare the same crops throughout this invocation
            rates = set_learning_rates(opt_g, opt_d, cfg, step + 1)
            logs = train_step(microbatches, model, head, teacher, disc, opt_g, opt_d, cfg,
                              grad_clip=args.grad_clip, counts=counts, asr=asr)
            ema.update(model)
            step += 1

            if args.grad_clip is not None:
                for name in clipped:
                    clipped[name] += logs[f"grad_norm/{name}"] > args.grad_clip

            time_up = time.monotonic() >= deadline
            final = time_up or step == t.num_steps
            if step % args.log_every == 0 or step == 1 or final:
                now = time.monotonic()
                interval = step - last_log
                dt = (now - t0) / interval
                t0, last_log = now, step
                if writer is not None:
                    writer.add_scalar("performance/seconds_per_step", dt, step)
                    writer.add_scalar("performance/audio_hours", step * t.accum_steps * t.batch_size *
                                      t.segment_seconds / 3600, step)
                    if device.type == "cuda":
                        writer.add_scalar("performance/peak_allocated_GiB",
                                          torch.cuda.max_memory_allocated(device) / 2**30, step)
                usage_vals = [v for k, v in logs.items() if k.startswith("usage/")]
                usage = sum(usage_vals) / len(usage_vals)  # levels used this step (quantizer dropout)
                main_logs = " ".join(f"{k} {v:.3f}" for k, v in logs.items() if not k.startswith("usage/"))
                print(f"step {step} | lr G {rates['lr/g']:.3g} D {rates['lr/d']:.3g} | {main_logs} | mean codebook usage {usage:.2f} | {dt:.2f}s/step", flush=True)
                if writer is not None:
                    if args.grad_clip is not None:
                        for name in clipped:
                            writer.add_scalar(f"train_window/clip_fraction/{name}", clipped[name] / interval, step)
                    for k, v in {**logs, **rates}.items():
                        writer.add_scalar(k, v, step)
                    for k, v in codebook_stats(counts).items():
                        writer.add_scalar(f"train_window/{k}", v, step)
                clipped = {"g": 0, "d": 0}
                counts.zero_()

            if step % args.save_every == 0 or step in args.keep_step or final:
                if args.mix_data and shutil.disk_usage(out_dir).free < 4 * 2**30:
                    raise RuntimeError("Less than 4 GiB free before saving the mixed-data checkpoint")
                save_checkpoint(out_dir / "last.pt", step, model, ema, head, disc, opt_g, opt_d, cfg)
                if step in args.keep_step:
                    retained = out_dir / f"step_{step}.pt"
                    retained.hardlink_to(out_dir / "last.pt")
                    if t.decay_steps and step == t.schedule_steps - t.decay_steps:
                        saved = torch.load(retained, mmap=True, weights_only=False, map_location="cpu")
                        if (saved["step"] != step or not {"model", "ema", "disc", "head", "cfg"} <= saved.keys()
                                or any(group["lr"] != peak for key, peak in (("opt_g", t.lr), ("opt_d", t.disc_lr))
                                       for group in saved[key]["param_groups"])):
                            raise RuntimeError(f"Invalid pre-decay checkpoint at {retained}")
                        del saved
                        print(f"Verified pre-decay checkpoint {retained} at peak learning rates.", flush=True)
                if validation is None:
                    save_audio_samples(out_dir / "samples", step, ema.model, preview, cfg.sample_rate, writer=writer)

            if validation is not None and (step % args.val_every == 0 or final):
                validation.evaluate(ema.model, teacher, step, out_dir, writer)
            if time_up:
                print(f"Time budget reached. Saved step {step}.", flush=True)
                break


if __name__ == "__main__":
    main()
