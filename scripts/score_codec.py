"""Score a saved local EMA or official Mimi independently of live training."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.tensorboard import SummaryWriter

from mimi import MimiConfig, MimiModel
from mimi.abx import abx, speech_files
from mimi.evaluation import CodecValidation
from mimi.speech_metrics import quality, whisper_wer
from scripts.evaluate_kyutai import KyutaiCodec, REVISION

# Keep the original greedy results and beam-search results in separate files and panels.
WER_BEAMS = {"wer": 1, "wer_extra": 1, "wer_extra_beam5": 5}


def load_codec(checkpoint):
    if checkpoint is None:
        return KyutaiCodec().eval(), 0, f"kyutai/mimi@{REVISION}"
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    cfg = saved["cfg"]
    if (cfg.sample_rate, cfg.frame_rate, cfg.quantizer.n_q, cfg.quantizer.bins) != (24000, 12.5, 8, 2048):
        raise ValueError("This benchmark targets 24 kHz, 8 x 2048 codes at 12.5 Hz")
    model = MimiModel(cfg)
    model.load_state_dict(saved["ema"])
    return model.eval(), saved["step"], str(checkpoint)


def report(out, step, source, name, metrics, **details):
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}_{step:07d}.json"
    if name in WER_BEAMS:
        for key in ("reference", "recon"):
            metrics[key + "_median_utterance_pct"] = median(
                100 * r[key + "_errors"] / r["words"] for r in details["clips"] if r["words"])
    result = dict(step=step, source=source, bitrate_kbps=1.1, metrics=metrics, **details)
    data = json.dumps(result, indent=2, allow_nan=False)
    if metrics:
        # TensorBoard treats an older step for a tag as a restart. Replay the
        # later points for those tags when adding a historical checkpoint.
        panel = "quality" if name == "mosnet" else name
        series = {step: metrics}
        for task in (("quality", "mosnet") if panel == "quality" else (name,)):
            for other in out.glob(f"{task}_[0-9]*.json"):
                if int(other.stem.rsplit("_", 1)[1]) > step:
                    row = json.loads(other.read_text())
                    series[row["step"]] = row["metrics"]
        with SummaryWriter(out / "tb") as writer:
            for n, scores in sorted(series.items()):
                for tag in metrics.keys() & scores.keys():
                    writer.add_scalar(f"extended/{panel}/{tag}", scores[tag], n)
    path.with_suffix(".tmp").write_text(data + "\n")
    path.with_suffix(".tmp").replace(path)
    print(path, metrics, flush=True)


def reconstruct(model, audio):
    padded = F.pad(audio, (0, -audio.size(-1) % 1920))
    decoded = model.decode(model.encode(padded[None, None]))[0, 0, :audio.size(-1)]
    if decoded.shape != audio.shape or not decoded.isfinite().all():
        raise ValueError("Invalid codec output")
    return decoded.clamp(-1, 1)


def validation_pairs(model, root, confirmation):
    selection = CodecValidation(root, MimiConfig(), 16)
    if confirmation:
        excluded = [str(path) for path, _ in selection.clips]
        selection = CodecValidation(root, MimiConfig(), 64, exclude=excluded)
    for path, clip in selection.clips:
        yield path, torch.stack((clip[0], reconstruct(model, clip[0])))


def wer_panel(paths, extra=False):
    rng = random.Random(42)
    primary = rng.sample(paths, 32)
    if not extra:
        return primary
    excluded = set(primary)
    return rng.sample([p for p in paths if p not in excluded], 200)


def wer_pairs(model, root, extra=False):
    for path in wer_panel(speech_files(root), extra):
        samples, sr = sf.read(path, dtype="float32")
        if sr != 16000:
            raise ValueError(path)
        ref = torch.from_numpy(samples)
        decoded = reconstruct(model, torchaudio.functional.resample(ref, sr, 24000))
        recon = torchaudio.functional.resample(decoded, 24000, sr)[:len(ref)].clamp(-1, 1)
        yield path, torch.stack((ref, recon))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--kyutai", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=Path("data/metrics"))
    parser.add_argument("--val-data", type=Path, default=Path("data/val"))
    parser.add_argument("--tasks", nargs="+", required=True,
                        choices=["abx_full", "abx_quick", "mosnet", "quality", "confirmation",
                                 *WER_BEAMS, "listening"])
    args = parser.parse_args()
    model, step, source = load_codec(args.checkpoint)
    print(f"Scoring {source}, step {step}", flush=True)
    for task in args.tasks:
        if (args.out / f"{task}_{step:07d}.json").exists():
            continue
        if task.startswith("abx_"):
            metrics = abx(model, args.assets, full=task == "abx_full")
            report(args.out, step, source, task, metrics)
        elif task == "listening":
            from scripts.listening import export_audio
            clips = export_audio(model, args.val_data, args.out, reconstruct, step)
            report(args.out, step, source, task, {}, clips=clips)
        else:
            if task in WER_BEAMS:
                metrics, rows = whisper_wer(wer_pairs(model, args.assets, extra=task != "wer"),
                                            beam_size=WER_BEAMS[task])
            else:
                pairs = validation_pairs(model, args.val_data, task == "confirmation")
                metrics, rows = quality(pairs, args.assets, task != "mosnet")
            report(args.out, step, source, task, metrics, clips=rows)


if __name__ == "__main__":
    main()
