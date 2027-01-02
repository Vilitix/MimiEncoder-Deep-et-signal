"""CPU-only speech quality, speaker and ASR probes for codec checkpoints."""

from statistics import fmean

import torch
import torch.nn.functional as F
import torchaudio

WHISPER_REVISION = "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"


class MOSNet:
    """Inference with Lo et al.'s original CNN-BLSTM HDF5 weights, without TensorFlow."""

    def __init__(self, path):
        import h5py

        with h5py.File(path) as file:
            def layer(name):
                parent = name.split("/")[0]
                group = file[f"model_weights/{parent}/{name}"]
                return {k.split(":")[0]: torch.from_numpy(v[()]) for k, v in group.items()}

            self.conv = [layer(f"conv2d_{n}") for n in range(1, 13)]
            self.lstm = [layer(f"bidirectional_1/{d}_lstm_1") for d in ("forward", "backward")]
            self.hidden = layer("time_distributed_2")
            self.score = layer("Frame_score")

    @staticmethod
    def _sequence(x, weights):
        # The saved Keras model specifies the legacy hard_sigmoid recurrent gates.
        h = c = x.new_zeros((x.size(0), 128))
        frames = []
        for u in (x @ weights["kernel"] + weights["bias"]).unbind(1):
            gates = u + h @ weights["recurrent_kernel"]
            i, f, _, o = (gates * .2 + .5).clamp(0, 1).chunk(4, -1)
            c = f * c + i * gates.chunk(4, -1)[2].tanh()
            h = o * c.tanh()
            frames.append(h)
        return torch.stack(frames, dim=1)

    @torch.inference_mode()
    def __call__(self, audio):
        """One score per unpadded 16 kHz waveform in [batch, samples]."""
        spec = torch.stft(audio, 512, hop_length=256, window=torch.hamming_window(512, periodic=False),
                          pad_mode="reflect", return_complex=True)
        x = spec.abs().transpose(1, 2).unsqueeze(1)
        for n, layer in enumerate(self.conv, 1):
            stride = 3 if n % 3 == 0 else 1
            # Keras SAME can pad the right edge only when the frequency stride is 3.
            extra = (-x.size(-1)) % stride
            left, right = (1, 1) if stride == 1 else (extra // 2, extra - extra // 2)
            x = F.conv2d(F.pad(x, (left, right, 1, 1)), layer["kernel"].permute(3, 2, 0, 1),
                         layer["bias"], stride=(1, stride)).relu()
        x = x.permute(0, 2, 3, 1).flatten(2)
        forward = self._sequence(x, self.lstm[0])
        backward = self._sequence(x.flip(1), self.lstm[1]).flip(1)
        x = torch.cat((forward, backward), dim=-1)
        x = (x @ self.hidden["kernel"] + self.hidden["bias"]).relu()
        return (x @ self.score["kernel"] + self.score["bias"]).mean(1).squeeze(-1)


def session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def speaker_embedding(model, audio):
    features = torchaudio.compliance.kaldi.fbank(
        audio[None] * 32768., num_mel_bins=80, sample_frequency=16000, dither=0.)
    features = features - features.mean(0)
    return torch.from_numpy(model.run(None, {"feats": features[None].numpy()})[0])


def quality(pairs, root, detailed):
    mos = MOSNet(root / "cnn_blstm.h5")
    if detailed:
        speaker = session(root / "speaker.onnx")
        utmos = session(root / "utmos.onnx")
    rows = []
    for path, pair in pairs:
        speech = torchaudio.functional.resample(pair, 24000, 16000).clamp(-1, 1)
        ref, recon = mos(speech).tolist()
        row = dict(clip=str(path), mosnet=recon, mosnet_reference=ref)
        if detailed:
            a, b = [speaker_embedding(speaker, x) for x in speech]
            row["speaker_cosine"] = F.cosine_similarity(a, b).item()
            for key, wav in zip(("utmos_reference", "utmos"), speech):
                row[key] = utmos.run(None, {"wave": wav[None].numpy()})[0].item()
        rows.append(row)
    averages = {k: fmean(r[k] for r in rows) for k in rows[0] if k != "clip"}
    return averages, rows


def word_errors(text, hypothesis):
    """Word Levenshtein distance and denominator, using English text normalization."""
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    normalize = EnglishTextNormalizer({})
    truth, prediction = [normalize(s).split() for s in (text, hypothesis)]
    row = list(range(len(prediction) + 1))
    for i, word in enumerate(truth, 1):
        next_row = [i]
        for j, guess in enumerate(prediction):
            next_row.append(min(row[j] + (word != guess), row[j + 1] + 1, next_row[-1] + 1))
        row = next_row
    return row[-1], len(truth)


def whisper_wer(pairs, *, beam_size=1):
    from faster_whisper import WhisperModel

    recognizer = WhisperModel("base", revision=WHISPER_REVISION, device="cpu", compute_type="int8",
                              cpu_threads=2, local_files_only=True)
    rows = []
    for path, pair in pairs:
        transcript = path.with_name(path.stem.rsplit("-", 1)[0] + ".trans.txt")
        text = next(line.split(" ", 1)[1] for line in transcript.read_text().splitlines()
                    if line.startswith(path.stem + " "))
        row = {"clip": path.stem, "text": text}
        for key, audio in zip(("reference", "recon"), pair):
            segments, _ = recognizer.transcribe(audio.numpy(), language="en", beam_size=beam_size,
                                                temperature=0., condition_on_previous_text=False)
            row[key] = " ".join(s.text.strip() for s in segments)
            row[key + "_errors"], row["words"] = word_errors(text, row[key])
        rows.append(row)
    words = sum(row["words"] for row in rows)
    metrics = {key + "_wer_pct": 100 * sum(r[key + "_errors"] for r in rows) / words
               for key in ("reference", "recon")}
    metrics["wer_gap_pp"] = metrics["recon_wer_pct"] - metrics["reference_wer_pct"]
    return dict(metrics, words=words), rows
