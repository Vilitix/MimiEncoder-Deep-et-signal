"""Step 11 — Data.

The paper trains on ~7M hours of mostly-English speech at 24 kHz with random
12 s windows. For a from-scratch learning run, start with something small
(LibriTTS-R, VCTK, LibriLight subset...) and shorter crops.
"""

import random
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class AudioCropDataset(Dataset):
    """Returns random mono crops [1, segment_samples] at `sample_rate`.

    __init__ only indexes the files (path, length, sample rate) from their headers: no audio is
    loaded. __getitem__ reads a crop, converts to mono, resamples, and pads.

    CHOICES, TODO(verify): files shorter than `min_seconds` are skipped; one random crop per
    file per epoch (an epoch = one pass over the files); optional random gain off by default.
    """

    def __init__(self, root: str | Path, sample_rate: int = 24_000, segment_seconds: float = 12.0,
                 extensions: tuple[str, ...] = (".wav", ".flac"), min_seconds: float = 1.0,
                 random_gain_db: float | None = None):
        self.root = Path(root)
        self.sample_rate = sample_rate
        self.segment_seconds = segment_seconds
        self.segment_samples = int(round(segment_seconds * sample_rate))  # 288000 at 24 kHz, 12 s
        self.random_gain_db = random_gain_db
        extensions = tuple(e.lower() for e in extensions)

        self.files: list[tuple[Path, int, int]] = []  # (path, num_frames, file_sample_rate)
        for path in sorted(self.root.rglob("*")):     # recursive, sorted = same order every run
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue
            info = sf.info(str(path))                 # header only: fast, no audio loaded
            if info.frames / info.samplerate < min_seconds:
                continue
            self.files.append((path, info.frames, info.samplerate))

        if not self.files:
            raise RuntimeError(f"no audio files with {extensions} (>= {min_seconds}s) under {self.root}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        _, n_frames, sr = self.files[idx]
        seg = round(self.segment_seconds * sr)
        return self.read_crop(idx, random.randint(0, max(0, n_frames - seg)))

    def read_crop(self, idx: int, start: int) -> torch.Tensor:
        """Read a crop beginning at a specified source-frame offset."""
        path, n_frames, sr = self.files[idx]
        seg = round(self.segment_seconds * sr)
        if path.suffix.lower() == ".mp3":
            # Decode short MP3 utterances from the beginning to avoid inexact frame seeks.
            audio, _ = sf.read(str(path), dtype="float32", always_2d=True)
            audio = audio[start:start + seg]
        else:
            audio, _ = sf.read(str(path), start=start, stop=min(start + seg, n_frames),
                               dtype="float32", always_2d=True)
        wav = torch.from_numpy(audio).t().mean(dim=0, keepdim=True)  # [1, frames], mono

        if sr != self.sample_rate:
            import torchaudio
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)

        #zero pad
        n = wav.shape[-1]
        if n < self.segment_samples:
            wav = F.pad(wav, (0, self.segment_samples - n))
        wav = wav[:, : self.segment_samples]

        # gain augmentation in case off in the paper
        if self.random_gain_db:
            gain_db = random.uniform(-self.random_gain_db, self.random_gain_db)
            wav = wav * (10 ** (gain_db / 20))

        return wav


def balanced_indices(original_size, extra_size, seed):
    """Alternate two independently shuffled pools in a concatenated dataset."""
    rng = torch.Generator().manual_seed(seed)

    def shuffled(n, offset):
        while True:
            for i in torch.randperm(n, generator=rng).tolist():
                yield offset + i

    for pair in zip(shuffled(original_size, 0), shuffled(extra_size, original_size)):
        yield from pair
