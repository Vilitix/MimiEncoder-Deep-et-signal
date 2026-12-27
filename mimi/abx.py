"""Within-speaker triphone discrimination on Libri-Light's dev-clean items."""

import math
import random
from collections import defaultdict
from statistics import fmean

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio


def dtw(x, y, distances):
    """Minimum cumulative cost divided by path length, diagonal first on ties."""
    if len(x) == len(y) == 1:
        return distances[x[0], y[0]]
    previous = [(0., 0)] + [(math.inf, 0)] * len(y)
    for i in x:
        row = [(math.inf, 0)]
        for j, k in enumerate(y):
            cost, size = min(previous[j], row[-1], previous[j + 1], key=lambda p: p[0])
            row.append((cost + distances[i, k], size + 1))
        previous = row
    return previous[-1][0] / previous[-1][1]


def within_error(items, codes, distances):
    """Libri-Light feature bounds, cosine DTW, cap ten, macro-average by contrast."""
    groups = defaultdict(lambda: defaultdict(list))
    for line in items:
        name, start, end, phone, left, right, speaker = line.split()
        if name not in codes:
            continue
        # Match ABXFeatureLoader's exclusive end index even at this low frame rate.
        a = max(0, math.ceil(float(start) * 12.5 - .5))
        b = math.floor(float(end) * 12.5 - .5)
        if b > a:
            segment = codes[name][a:b]
            if len(segment):
                groups[speaker, left, right][phone].append(segment)

    rng = random.Random(0)
    contexts = defaultdict(list)
    trials = 0
    for (speaker, _, _), phones in groups.items():
        for p, positives in phones.items():
            if len(positives) < 2:
                continue
            for q, negatives in phones.items():
                if p == q:
                    continue
                other = rng.sample(negatives, 10) if len(negatives) > 10 else negatives
                same = rng.sample(positives, 10) if len(positives) > 10 else positives
                errors = 0.
                for i, x in enumerate(same):
                    wrong = [dtw(x, b, distances) for b in other]
                    for j, a in enumerate(same):
                        if i != j:
                            d = dtw(x, a, distances)
                            errors += sum(1. if d > w else .5 if d == w else 0. for w in wrong)
                n = len(same) * (len(same) - 1) * len(other)
                trials += n
                contexts[p, q, speaker].append(errors / n)
    if not trials:
        raise ValueError("No within-speaker ABX trials. Check the audio and item IDs.")
    contrasts = defaultdict(list)
    for (p, q, _), scores in contexts.items():
        contrasts[p, q].append(fmean(scores))
    return {"error_pct": 100 * fmean(map(fmean, contrasts.values())),
            "trials": trials, "contrasts": len(contrasts), "utterances": len(codes)}


def speech_files(root):
    paths = sorted((root / "LibriSpeech/dev-clean").rglob("*.flac"))
    if len(paths) != 2703:
        raise ValueError(f"Expected 2703 LibriSpeech dev-clean utterances, found {len(paths)}")
    return paths


@torch.inference_mode()
def abx(model, root, full=False):
    """Extract Q0 IDs on whole utterances. Look up distances in projected latent space."""
    paths = speech_files(root)
    if not full:
        speakers = random.Random(0).sample(sorted({p.parts[-3] for p in paths}), 4)
        paths = [p for p in paths if p.parts[-3] in speakers]
    device = next(model.parameters()).device
    codec = getattr(model, "codec", model)
    ids = torch.arange(2048, device=device)[None, None]
    vectors = codec.quantizer.decode(ids)[0].T.double().cpu()
    if not vectors.isfinite().all() or (vectors.norm(dim=1) == 0).any():
        raise ValueError("Invalid semantic codebook")
    normalized = F.normalize(vectors)
    distances = ((normalized @ normalized.T).clamp(-1, 1).acos() / math.pi).float().numpy()
    np.fill_diagonal(distances, 0.)
    codes = {}
    resample = torchaudio.transforms.Resample(16000, 24000)
    for i, path in enumerate(paths):
        wav, sr = sf.read(path, dtype="float32")
        if sr != 16000 or wav.ndim != 1:
            raise ValueError(f"Expected 16 kHz mono in {path}")
        audio = resample(torch.from_numpy(wav))[None, None].to(device)
        audio = F.pad(audio, (0, -audio.size(-1) % 1920))
        if codec is model:
            tokens = codec.quantizer.rvq_first.encode(codec._to_latent(audio))
        else:
            tokens = codec.encode(audio, num_quantizers=1).audio_codes
        if tokens.shape != (1, 1, audio.size(-1) // 1920):
            raise ValueError(f"Unexpected semantic token count for {path}")
        codes[path.stem] = tokens[0, 0].tolist()
        if (i + 1) % 250 == 0:
            print(f"ABX encoded {i + 1}/{len(paths)}", flush=True)
    with (root / "dev-clean.item").open() as f:
        next(f)
        return within_error(f, codes, distances)
