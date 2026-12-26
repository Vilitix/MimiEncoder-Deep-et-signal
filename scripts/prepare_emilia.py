"""Prepare the English and French Emilia-YODAS portions of Option A after HF access approval."""

import io
import math
import tarfile
from pathlib import Path

import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import GatedRepoError

REPO = "Amphion/Emilia-Dataset"
SAMPLE_RATE = 24_000


def prepare_shard(archive, output, seconds):
    """Decode audio members only, preserving existing FLACs when a run is resumed."""
    import numpy as np
    from scipy.signal import resample_poly

    output.mkdir(parents=True, exist_ok=True)
    total = 0
    with tarfile.open(archive, mode="r|*") as shard:
        for member in shard:
            name = Path(member.name)
            if not member.isfile() or name.suffix.lower() not in (".mp3", ".wav", ".flac"):
                continue
            path = output / (name.stem + ".flac")
            if not path.exists():
                try:
                    audio, sr = sf.read(io.BytesIO(shard.extractfile(member).read()),
                                        dtype="float32", always_2d=True)
                except sf.LibsndfileError as exc:
                    print(f"Skipping {member.name}: {exc}")
                    continue
                if sr < SAMPLE_RATE or len(audio) < 2 * sr or not np.isfinite(audio).all():
                    continue
                audio = audio.mean(axis=1)
                if sr != SAMPLE_RATE:
                    divisor = math.gcd(sr, SAMPLE_RATE)
                    audio = resample_poly(audio, SAMPLE_RATE // divisor, sr // divisor)
                if np.mean(audio ** 2) < 1e-8:
                    continue
                tmp = path.with_suffix(".partial")
                sf.write(tmp, audio, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
                tmp.replace(path)
            total += sf.info(path).frames
            if total >= seconds * SAMPLE_RATE:
                break
    return total / SAMPLE_RATE


def main():
    api = HfApi()
    try:
        api.auth_check(REPO, repo_type="dataset")
    except GatedRepoError:
        raise SystemExit(f"Access required. Review https://huggingface.co/datasets/{REPO} and log in with hf auth login.")
    for lang, hours in (("EN", 30), ("FR", 15)):
        duration = 0
        for item in api.list_repo_tree(REPO, f"Emilia-YODAS/{lang}", repo_type="dataset", recursive=True):
            if not item.path.endswith(".tar"):
                continue
            archive = hf_hub_download(REPO, item.path, repo_type="dataset", local_dir="data/archives")
            output = Path("data/train") / Path(item.path).with_suffix("")
            duration += prepare_shard(archive, output, hours * 3600 - duration)
            print(f"{lang}: {duration / 3600:.3f} hours prepared", flush=True)
            if duration >= hours * 3600:
                break
        else:
            raise RuntimeError(f"Ran out of {lang} shards after {duration / 3600:.3f} hours")


if __name__ == "__main__":
    main()
