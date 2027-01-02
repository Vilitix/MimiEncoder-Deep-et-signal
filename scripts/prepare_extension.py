"""Build the 100 h extension from cached Emilia shards, retaining the original MP3 bytes."""
import io
import json
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf


def source(stem):
    return stem.rsplit("_", 1)[0]


def prepare():
    root = Path("data/extension")
    archive = Path("data/archives/Emilia-YODAS")
    seen = {p.stem for p in Path("data/train/Emilia-YODAS").rglob("*.flac")}
    if not seen:
        raise RuntimeError("Missing original Emilia split")
    used = {source(stem) for stem in seen}
    held = set()
    counts, seconds, val = Counter(), Counter(), Counter()
    for lang, number in (("EN", 0), ("FR", 0), ("EN", 1)):
        path = archive / lang / f"{lang}-B{number:06d}.tar"
        print(f"Reading {path}", flush=True)
        with tarfile.open(path, mode="r|*") as shard:
            for member in shard:
                name = Path(member.name)
                if not member.isfile() or name.suffix != ".mp3" or name.stem in seen:
                    continue
                group = source(name.stem)
                if group in held:
                    continue
                raw = shard.extractfile(member).read()
                try:
                    audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
                except sf.LibsndfileError:
                    continue
                if sr != 24000 or audio.ndim != 1 or len(audio) < 2 * sr or not np.isfinite(audio).all():
                    continue
                if np.mean(audio ** 2) < 1e-8:
                    continue
                seen.add(name.stem)
                if group not in used and val[lang] < {"EN": 12, "FR": 4}[lang] and len(audio) >= 4 * sr:
                    mid = (len(audio) - 4 * sr) // 2
                    if np.mean(audio[mid:mid + 4 * sr] ** 2) < 1e-6:
                        continue
                    held.add(group)
                    val[lang] += 1
                    dest = root / "val" / name.with_suffix(".flac").name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(dest, audio, sr, subtype="PCM_16")
                else:
                    used.add(group)
                    dest = root / "train" / lang / name.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(raw)
                    counts[lang] += 1
                    seconds[lang] += len(audio) / sr
                if sum(seconds.values()) >= 360000:
                    break
        print(counts, seconds, val, flush=True)
    if len(held) != 16 or sum(seconds.values()) < 360000 or used & held:
        raise RuntimeError("Incomplete or overlapping splits")
    info = dict(files=counts, seconds=seconds, validation=val)
    (root / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    prepare()
