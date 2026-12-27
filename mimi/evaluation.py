"""Fixed-rate codec evaluation on a deterministic, held-out speech panel."""

import json
import math
import random
import warnings
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F

from mimi.data import AudioCropDataset
from mimi.losses.adversarial import multi_scale_mel_loss


def multi_resolution_stft_distance(ref, recon):
    """Mean spectral convergence + log-magnitude L1 at four FFT sizes."""
    distances = []
    for size in (256, 512, 1024, 2048):
        spectra = torch.stft(
            torch.stack((ref, recon)), size, hop_length=size // 4,
            window=torch.hann_window(size, device=ref.device), center=False,
            return_complex=True,
        ).abs()
        x, y = spectra.unbind()
        convergence = (x - y).norm() / x.norm().clamp_min(1e-8)
        log_distance = F.l1_loss(x.clamp_min(1e-5).log(), y.clamp_min(1e-5).log())
        distances.append(convergence + log_distance)
    return torch.stack(distances).mean()


def codebook_stats(counts):
    """Per-level exp(entropy) and fraction of entries observed, ignoring unused levels."""
    result = {}
    for i, row in enumerate(counts.cpu()):
        active = row[row > 0]
        if active.numel():
            p = active.double() / active.sum()
            result[f"perplexity/q{i}"] = float(torch.exp(-(p * p.log()).sum()))
            result[f"utilization/q{i}"] = active.numel() / row.numel()
            result[f"tokens/q{i}"] = int(active.sum())
    return result


def _visqol_api():
    try:
        from visqol import VisqolApi

        api = VisqolApi()
        # Pin the polynomial speech mapper so scores are independent of TFLite availability.
        api.create(mode="speech", use_lattice_model=False)
        return api
    except (ImportError, OSError, RuntimeError) as exc:
        print(f"Skipping ViSQOL (optional speech API or model unavailable: {exc})")
        return None


class CodecValidation:
    """Compare EMA checkpoints on the same center crops, including across restarts."""

    def __init__(self, root, cfg, n_clips, seconds=4, exclude=()):
        from pystoi import stoi

        self.stoi = stoi
        self.cfg = cfg
        self.visqol = _visqol_api()
        dataset = AudioCropDataset(root, cfg.sample_rate, seconds, min_seconds=seconds)
        # A local RNG keeps validation independent of training seeds and batch order.
        excluded = set(exclude)
        pool = [i for i, (path, _, _) in enumerate(dataset.files) if str(path.relative_to(root)) not in excluded]
        indices = random.Random(0).sample(pool, min(n_clips, len(pool)))
        self.clips = []
        for i in indices:
            path, frames, sr = dataset.files[i]
            start = (frames - round(sr * seconds)) // 2
            wav = dataset.read_crop(i, start)
            if wav.isfinite().all() and wav.square().mean() > 1e-8:
                self.clips.append((path.relative_to(root), wav))
        if not self.clips:
            raise ValueError(f"No non-silent validation clips in {root}")
        print(f"Validation: {len(self.clips)} fixed {seconds}s clips, {cfg.bitrate_kbps:g} kbps")

    @torch.no_grad()
    def evaluate(self, model, teacher, step, out_dir, writer):
        import torchaudio

        cfg = self.cfg
        sr = cfg.sample_rate
        device = next(model.parameters()).device
        counts = torch.zeros(cfg.quantizer.n_q, cfg.quantizer.bins, dtype=torch.long)
        scores = {}
        rate = f"{cfg.bitrate_kbps:g}kbps"
        sample_dir = out_dir / "validation" / rate
        sample_dir.mkdir(parents=True, exist_ok=True)

        def record(key, value):
            value = float(value)
            if math.isfinite(value):
                scores.setdefault(key, []).append(value)
            else:
                warnings.warn(f"Non-finite {key} on {path}, skipping this score")

        for i, (path, clip) in enumerate(self.clips):
            wav = clip.unsqueeze(0).to(device)
            codes = model.encode(wav)
            indices = codes[0].cpu()
            counts.scatter_add_(1, indices, torch.ones_like(indices))
            decoded = model.decode(codes)[..., :wav.size(-1)]
            if not torch.isfinite(decoded).all():
                raise FloatingPointError(f"Non-finite EMA output on {path} at step {step}")
            record("clipped_fraction", (decoded.abs() > 1).float().mean())
            decoded = decoded.clamp(-1, 1)
            ref, recon = wav[0, 0], decoded[0, 0]
            record("mr_stft", multi_resolution_stft_distance(ref, recon))
            record("log_mel", multi_scale_mel_loss(wav, decoded, sr))
            if teacher is not None:
                real_features, recon_features = teacher(torch.cat((wav, decoded))).unbind()
                record("wavlm_cosine", F.cosine_similarity(real_features, recon_features, dim=-1).mean())

            pair = torch.stack((ref, recon)).cpu()
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message="Not enough STFT frames.*")
                try:
                    record("stoi", self.stoi(*pair.numpy(), sr))
                except RuntimeWarning as exc:
                    warnings.warn(f"STOI skipped on {path}: {exc}")
            if self.visqol is not None:
                speech = torchaudio.functional.resample(pair, sr, 16000).double().numpy()
                try:
                    record("visqol_moslqo", self.visqol.measure_from_arrays(*speech, sample_rate=16000).moslqo)
                except (RuntimeError, ValueError) as exc:
                    warnings.warn(f"ViSQOL skipped on {path}: {exc}")

            if i < 2:
                for name, audio in zip(("reference", "recon"), pair):
                    filename = f"clip{i}_{name}" if name == "reference" else f"clip{i}_{name}_{step:07d}"
                    sf.write(sample_dir / f"{filename}.wav", audio.numpy(), sr)
                    if writer is not None:
                        writer.add_audio(f"listening/{rate}/clip{i}/{name}", audio[None], step, sample_rate=sr)

        metrics = {k: sum(v) / len(v) for k, v in scores.items()}
        print(f"Validation step {step} ({rate})", " ".join(f"{k} {v:.4f}" for k, v in metrics.items()), flush=True)
        metrics.update(codebook_stats(counts))
        for k in ("stoi", "visqol_moslqo"):
            metrics[f"{k}_clips"] = len(scores.get(k, []))
        report = {"step": step, "bitrate_kbps": cfg.bitrate_kbps,
                  "clips": [str(path) for path, _ in self.clips], "metrics": metrics}
        (sample_dir / f"metrics_{step:07d}.json").write_text(json.dumps(report, indent=2) + "\n")
        if writer is not None:
            for k, v in metrics.items():
                writer.add_scalar(f"val/{rate}/{k}", v, step)
            writer.flush()
        return metrics
