"""Fetch the pinned benchmark assets for scripts.score_codec."""

import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

from mimi.speech_metrics import WHISPER_REVISION


def download(path, url, checksum):
    target = path if path.exists() else path.with_suffix(".part")
    if target != path:
        print(f"Downloading {url}", flush=True)
        with urllib.request.urlopen(url, timeout=90) as response, target.open("wb") as file:
            shutil.copyfileobj(response, file)
    digest = hashlib.sha256()
    with target.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != checksum:
        raise ValueError(f"Unexpected checksum for {target}")
    if target != path:
        target.replace(path)


def main():
    root = Path("data/metrics")
    root.mkdir(exist_ok=True, parents=True)
    download(root / "cnn_blstm.h5",
             "https://raw.githubusercontent.com/lochenchou/MOSNet/3ea20beaa3c1e886464fe0b1b9807fa62c732029/pre_trained/cnn_blstm.h5",
             "78b75e7d76ee6074ea7d57dcffa56d0c90be9d3d8dedc2217e25e259423cb756")
    download(root / "utmos.onnx",
             "https://huggingface.co/OpenVoiceOS-Model-Exports/utmos-onnx/resolve/417c324a2fbdaea0ed5db3c719ff108e18b8f019/utmos22_strong.onnx",
             "ece7ddb0999d0f12ffe8d7586b3618b8b6fa89269b5152288e4440d686409f69")
    download(root / "speaker.onnx",
             "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/f0c48c298fd835726c27956a5d617bad7115627e/voxceleb_resnet34_LM.onnx",
             "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068")
    download(root / "abx.tgz", "https://dl.fbaipublicfiles.com/librilight/data/ABX_data.tgz",
             "35bb2c9924270a00a2a250e88ba7d16647ae14db940bd22ba7e02001cb3ef77d")
    download(root / "speech.tar.gz", "https://www.openslr.org/resources/12/dev-clean.tar.gz",
             "76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3")
    with tarfile.open(root / "abx.tgz") as archive:
        content = archive.extractfile("ABX_data/dev-clean.item").read()
        (root / "dev-clean.item").write_bytes(content)
    with tarfile.open(root / "speech.tar.gz") as archive:
        for file in archive:
            if file.isfile() and file.name.startswith("LibriSpeech/dev-clean/") and ".." not in Path(file.name).parts:
                path = root / file.name
                if not path.exists() or path.stat().st_size != file.size:
                    path.parent.mkdir(exist_ok=True, parents=True)
                    with path.open("wb") as out:
                        shutil.copyfileobj(archive.extractfile(file), out)
    snapshot_download("Systran/faster-whisper-base", revision=WHISPER_REVISION,
                      allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"])


if __name__ == "__main__":
    main()
