import math
import sys

import pytest
import soundfile as sf
import torch

from scripts import train
from tests.test_model import small_cfg


def test_preclip_norm():
    p = torch.nn.Parameter(torch.zeros(2))
    p.grad = torch.tensor([3., 4.])
    assert train._clip([p], None) == 5
    assert train._clip([p], 1.) == 5
    assert p.grad.norm().item() == pytest.approx(1.)
    p.grad.fill_(float("nan"))
    with pytest.raises(RuntimeError, match="non-finite"):
        train._clip([p], None)


def test_training_events(tmp_path, monkeypatch):
    pytest.importorskip("tensorboard")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    cfg = small_cfg()
    cfg.discriminator.filters = 4
    monkeypatch.setattr(train, "MimiConfig", lambda: cfg)
    sf.write(tmp_path / "input.wav", torch.randn(24000).numpy() * 0.1, 24000)
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", [
        "train", "--data", str(tmp_path), "--out", str(out), "--no-distill",
        "--device", "cpu", "--num-workers", "0", "--segment-seconds", "0.24",
        "--batch-size", "1", "--steps", "2", "--save-every", "1",
    ])
    train.main()
    events = EventAccumulator(str(out / "tb")).Reload()
    for tag in ("grad_norm/d", "grad_norm/g", "d", "g", "feat", "commit", "usage/q0",
                "performance/seconds_per_step"):
        values = events.Scalars(tag)
        assert [x.step for x in values] == [1, 2]
        assert all(math.isfinite(x.value) for x in values)
    for tag in ("perplexity", "utilization", "tokens"):
        assert len(events.Scalars(f"train_window/{tag}/q0")) == 2
    first, last = events.Audio("audio/0/real")
    assert first.encoded_audio_string == last.encoded_audio_string
    assert events.Audio("audio/0/recon")[-1].sample_rate == 24000
