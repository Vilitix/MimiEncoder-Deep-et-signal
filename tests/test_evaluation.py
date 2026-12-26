import random

import pytest
import soundfile as sf
import torch

from mimi.evaluation import CodecValidation, codebook_stats, multi_resolution_stft_distance
from tests.test_model import small_cfg


def test_codebook_stats():
    stats = codebook_stats(torch.tensor([[0, 0, 4, 4], [9, 0, 0, 0], [0, 0, 0, 0]]))
    assert stats["perplexity/q0"] == pytest.approx(2)
    assert stats["utilization/q0"] == .5
    assert stats["tokens/q0"] == 8
    assert stats["perplexity/q1"] == 1
    assert "perplexity/q2" not in stats


def test_stft_silence():
    x = torch.zeros(24000)
    assert multi_resolution_stft_distance(x, x) == 0
    assert multi_resolution_stft_distance(x, torch.randn_like(x)).isfinite()


class IdentityCodec(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))

    def encode(self, wav):
        self.wav = wav
        return torch.zeros(1, 8, 50, dtype=torch.long)

    def decode(self, codes):
        return self.wav * self.scale


def test_validation_fixed_panel_and_metrics(tmp_path):
    pytest.importorskip("tensorboard")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter

    cfg = small_cfg()
    wav = torch.randn(24000 * 5) * 0.1
    sf.write(tmp_path / "input.wav", wav.numpy(), 24000)
    state = random.getstate()
    panel = CodecValidation(tmp_path, cfg, 1)
    assert random.getstate() == state
    torch.testing.assert_close(panel.clips[0][1][0], wav[12000:-12000], atol=4e-5, rtol=0)
    model = IdentityCodec().eval()
    with SummaryWriter(tmp_path / "tb") as writer:
        scores = panel.evaluate(model, lambda x: x.reshape(2, 100, -1), 5, tmp_path, writer)
        model.scale.data.zero_()
        panel.visqol = None
        degraded = panel.evaluate(model, None, 10, tmp_path, writer)
    assert scores["mr_stft"] == scores["log_mel"] == 0
    assert scores["stoi"] == pytest.approx(1, abs=1e-4)
    assert scores["wavlm_cosine"] == pytest.approx(1)
    if "visqol_moslqo" in scores:
        assert 1 <= scores["visqol_moslqo"] <= 5
    assert scores["tokens/q7"] == 50
    assert degraded["mr_stft"] > 0 and degraded["log_mel"] > 0
    assert degraded["stoi"] < scores["stoi"]
    assert "visqol_moslqo" not in degraded and "wavlm_cosine" not in degraded
    events = EventAccumulator(str(tmp_path / "tb")).Reload()
    rate = f"{cfg.bitrate_kbps:g}kbps"
    assert [v.step for v in events.Scalars(f"val/{rate}/stoi")] == [5, 10]
    refs = events.Audio(f"listening/{rate}/clip0/reference")
    assert refs[0].encoded_audio_string == refs[1].encoded_audio_string
    assert len(list((tmp_path / "validation" / rate).glob("*recon*.wav"))) == 2


def test_prepare_emilia_shard(tmp_path):
    import io
    import tarfile
    from scripts.prepare_emilia import prepare_shard

    archive = tmp_path / "fake.tar"
    with tarfile.open(archive, "w") as tar:
        for i, sr in enumerate([16000, 48000, 24000]):
            buf = io.BytesIO()
            sf.write(buf, torch.randn(sr * 3, 2).numpy() * .1, sr, format="WAV")
            entry = tarfile.TarInfo(name=f"group/speech_{i}.wav")
            entry.size = buf.tell()
            buf.seek(0)
            tar.addfile(entry, buf)
    output = tmp_path / "speech"
    for _ in range(2):
        assert prepare_shard(archive, output, 2) == 3
        assert list(output.iterdir()) == [output / "speech_1.flac"]
        info = sf.info(output / "speech_1.flac")
        assert info.samplerate == 24000 and info.channels == 1
