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


def test_wsd_phases():
    from mimi.config import TrainConfig

    t = TrainConfig(num_steps=8)
    assert [t.lr_factor(i) for i in range(1, 9)] == [1.] * 8
    t.warmup_steps = 3
    assert [t.lr_factor(i) for i in range(1, 5)] == pytest.approx([.01, .505, 1, 1])
    t.decay_steps = 4
    t.validate_schedule()
    assert t.schedule_steps == 8
    assert t.lr_factor(4) == 1
    assert t.lr_factor(5) == pytest.approx(.1 + .45 * (1 + math.cos(math.pi / 4)))
    assert t.lr_factor(6) == pytest.approx(.55)
    assert t.lr_factor(8) == t.lr_factor(9) == .1


@pytest.mark.parametrize("kwargs", [
    {"warmup_steps": -1}, {"decay_steps": -1}, {"warmup_steps": 4, "decay_steps": 2},
    {"lr": float("nan")}, {"disc_lr": 0}, {"min_lr_factor": 2}, {"warmup_start_factor": -.5},
])
def test_bad_schedule(kwargs):
    from mimi.config import TrainConfig

    with pytest.raises(ValueError):
        TrainConfig(num_steps=5, **kwargs).validate_schedule()


def test_wsd_resume_and_override(tmp_path, monkeypatch):
    pytest.importorskip("tensorboard")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    cfg = small_cfg()
    cfg.discriminator.filters = 4
    monkeypatch.setattr(train, "MimiConfig", lambda: cfg)
    data = tmp_path / "input"
    data.mkdir()
    sf.write(data / "input.wav", torch.randn(24000).numpy() * .1, 24000)
    out = tmp_path / "run"
    base = ["train", "--data", str(data), "--out", str(out), "--no-distill", "--device", "cpu",
            "--num-workers", "0", "--grad-clip", "1", "--log-every", "1"]
    monkeypatch.setattr(sys, "argv", base + [
        "--batch-size", "1", "--segment-seconds", "0.24", "--steps", "2",
        "--warmup-steps", "3", "--schedule-steps", "6", "--decay-steps", "2",
        "--lr", ".0004", "--disc-lr", ".0002",
    ])
    train.main()
    path = out / "last.pt"
    monkeypatch.setattr(sys, "argv", base + ["--resume", str(path), "--steps", "5"])
    train.main()
    monkeypatch.setattr(sys, "argv", base + ["--resume", str(path), "--steps", "7", "--disc-lr", ".0001"])
    train.main()
    events = EventAccumulator(str(out / "tb")).Reload()
    for name, peak in (("g", .0004), ("d", .0002)):
        rates = events.Scalars("lr/" + name)
        assert [x.step for x in rates] == list(range(1, 8))
        end = .1 if name == "g" else .05
        assert [x.value / peak for x in rates] == pytest.approx([.01, .505, 1, 1, .55, end, end])
        assert all(0 <= x.value <= 1 for x in events.Scalars("train_window/clip_fraction/" + name))
    checkpoint = torch.load(path, weights_only=False)
    assert all(group["lr"] == pytest.approx(.00004) for group in checkpoint["opt_g"]["param_groups"])


def test_time_budget_saves_before_schedule_ends(tmp_path, monkeypatch):
    cfg = small_cfg()
    cfg.discriminator.filters = 4
    monkeypatch.setattr(train, "MimiConfig", lambda: cfg)
    sf.write(tmp_path / "input.wav", torch.randn(24000).numpy() * 0.1, 24000)
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", [
        "train", "--data", str(tmp_path), "--out", str(out), "--no-distill",
        "--device", "cpu", "--num-workers", "0", "--segment-seconds", "0.24",
        "--batch-size", "1", "--steps", "100", "--max-minutes", "0.000001",
        "--decay-steps", "20", "--warmup-steps", "10",
    ])
    train.main()
    ckpt = torch.load(out / "last.pt", weights_only=False)
    assert ckpt["step"] == 1
    assert ckpt["cfg"].train.schedule_steps == 100
    assert ckpt["opt_g"]["param_groups"][0]["lr"] == pytest.approx(.000008)
    assert not (out / "last.pt.tmp").exists()
