"""Generate local, blinded listening comparisons from matched codec reconstructions."""

import json
import os
import random
from pathlib import Path

import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from mimi.data import AudioCropDataset


def export_audio(model, root, out, reconstruct, step):
    panel = AudioCropDataset(root, 24000, 10, min_seconds=10)
    folder = out / f"audio_{step:07d}"
    folder.mkdir(exist_ok=True, parents=True)
    names = []
    for i, index in enumerate(random.Random(13).sample(range(len(panel)), 30)):
        path, frames, sr = panel.files[index]
        names.append(str(path.relative_to(root)))
        clip = panel.read_crop(index, (frames - 10 * sr) // 2)[0]
        if i == 0:
            print("Preparing 30 ten-second listening trials", flush=True)
        for label, audio in [
            ("ref", clip.numpy()),
            ("anchor", sosfiltfilt(butter(8, 3500, fs=24000, output="sos"), clip.numpy())),
            ("codec", reconstruct(model, clip).numpy()),
        ]:
            sf.write(folder / f"{label}_{i}.wav", audio, 24000)
    return names


def build_page(out, official):
    """Include only finished conditions so an open session stays consistent."""
    sources = []
    for directory in (official, out):
        for path in sorted(directory.glob("listening_*.json")):
            info = json.loads(path.read_text())
            if sources and info["clips"] != clips:
                raise ValueError(f"Unmatched listening panel in {path}")
            clips = info["clips"]
            label = "Kyutai" if directory == official else f"Step {info['step']}"
            prefix = Path(os.path.relpath(directory / f"audio_{info['step']:07d}", out))
            sources.append([label, str(prefix / "codec_")])
    if len(sources) < 2 or sources[0][0] != "Kyutai":
        return
    base = Path(sources[0][1]).parent
    sources += [["Hidden reference", str(base / "ref_")], ["3.5 kHz anchor", str(base / "anchor_")]]
    template = Path(__file__).with_name("listening.html").read_text()
    page = out / "listen.html"
    page.with_suffix(".tmp").write_text(template.replace("/*SOURCES*/", json.dumps(sources)))
    page.with_suffix(".tmp").replace(page)
    print(f"Listening panel ready at {page}", flush=True)
