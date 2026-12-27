"""Score the published Kyutai codec with the same audio, metrics and payload as local Mimi."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from mimi import MimiConfig
from mimi.evaluation import CodecValidation
from mimi.losses import WavLMTeacher

REVISION = "89091b3e466eb6a9d11e537bf26b144f194978f7"


class KyutaiCodec(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import MimiModel

        self.codec = MimiModel.from_pretrained("kyutai/mimi", revision=REVISION, use_safetensors=True)
        config = self.codec.config
        if config.sampling_rate != 24000 or config.codebook_size != 2048:
            raise ValueError("Unexpected Kyutai sampling rate or codebook size")

    def encode(self, wav):
        codes = self.codec.encode(wav, num_quantizers=8).audio_codes
        if codes.shape != (wav.size(0), 8, wav.size(-1) // 1920):
            raise ValueError(f"Unexpected code dimensions {codes.shape} for 1.1 kbps")
        return codes

    def decode(self, codes):
        return self.codec.decode(codes).audio_values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-data", type=Path, default=Path("data/val"))
    parser.add_argument("--out", type=Path, default=Path("runs/kyutai"))
    parser.add_argument("--val-clips", type=int, default=16)
    parser.add_argument("--exclude", type=Path, help="exclude clips from a previous validation JSON")
    parser.add_argument("--checkpoint", type=Path, help="score local EMA instead of Kyutai (use a separate --out)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    excluded = json.loads(args.exclude.read_text())["clips"] if args.exclude else ()
    cfg = MimiConfig()
    if args.checkpoint:
        from mimi import MimiModel
        if args.out == Path("runs/kyutai"):
            parser.error("Choose a separate output directory for local EMA")
        saved = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
        cfg = saved["cfg"]
        model = MimiModel(cfg)
        model.load_state_dict(saved["ema"])
        step = saved["step"]
        source = {"checkpoint": str(args.checkpoint), "step": step}
    else:
        model = KyutaiCodec()
        step = 0
        source = {"model": "kyutai/mimi", "revision": REVISION, "codebooks": 8, "frame_rate": 12.5}
    panel = CodecValidation(args.val_data, cfg, args.val_clips, exclude=excluded)
    model.eval().to(args.device)
    teacher = WavLMTeacher().eval().to(args.device)
    with SummaryWriter(args.out / "tb") as writer:
        panel.evaluate(model, teacher, step, args.out, writer)
    (args.out / "source.json").write_text(json.dumps(source, indent=2) + "\n")


if __name__ == "__main__":
    main()
