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


def test_rewarm_from_checkpoint():
    from mimi.config import TrainConfig

    t = TrainConfig(warmup_after=100000, warmup_steps=2000, warmup_start_factor=.2,
                    schedule_steps=150000, decay_steps=10000)
    t.validate_schedule()
    assert [t.lr_factor(s) for s in (100001, 102000, 140000, 145000, 150000)] == pytest.approx(
        [.2, 1, 1, .55, .1])
    t.schedule_steps = 110000
    with pytest.raises(ValueError):
        t.validate_schedule()


def test_balanced_data_repeats_smaller_pool():
    from itertools import islice
    from mimi.data import balanced_indices

    indices = list(islice(balanced_indices(7, 3, 42), 42))
    assert indices == list(islice(balanced_indices(7, 3, 42), 42))
    for i in range(0, 42, 14):
        assert sorted(indices[i:i+14:2]) == list(range(7))
    for i in range(1, 42, 6):
        assert sorted(indices[i:i+6:2]) == [7, 8, 9]


def test_mixed_loader_workers(tmp_path):
    from mimi.data import AudioCropDataset, balanced_indices
    from torch.utils.data import DataLoader

    sf.write(tmp_path / "old.wav", torch.ones(48000).numpy() * .1, 24000)
    sf.write(tmp_path / "new.mp3", torch.zeros(48000).numpy(), 24000)
    a = AudioCropDataset(tmp_path, segment_seconds=2)
    b = AudioCropDataset(tmp_path, segment_seconds=2, extensions=(".mp3",))
    loader = DataLoader(a + b, batch_size=8, sampler=balanced_indices(1, 1, 3), num_workers=2)
    batch = next(iter(loader))
    assert batch.shape == (8, 1, 48000)
    assert batch[::2].mean() > .09 and batch[1::2].abs().max() < .001


def test_speed_options_preserve_checkpoint_and_ema(monkeypatch):
    from argparse import ArgumentParser

    parser = ArgumentParser()
    train.add_speed_options(parser)
    args = parser.parse_args(["--compile-transformers", "default", "--disc-channels-last"])
    cfg = small_cfg()
    cfg.discriminator.filters = 4
    model = train.MimiModel(cfg)
    ema = train.WeightEMA(model, .99)
    disc = train.MultiScaleSTFTDiscriminator(cfg.discriminator)
    before = list(model.parameters()) + list(disc.parameters())
    calls = []

    def compile_eager(module, *, mode, fullgraph, dynamic):
        calls.append(module)
        torch.nn.Module.compile(module, backend="eager", fullgraph=fullgraph, dynamic=dynamic)

    monkeypatch.setattr(type(model.encoder_transformer), "compile", compile_eager)
    train.configure_speed(args, model, disc)
    assert calls == [model.encoder_transformer, model.decoder_transformer]
    assert all(x is y for x, y in zip(before, list(model.parameters()) + list(disc.parameters())))
    x = torch.randn(1, cfg.seanet.dimension, 10, requires_grad=True)
    actual = model.encoder_transformer(x)
    torch.testing.assert_close(actual, ema.model.encoder_transformer(x))
    actual.sum().backward()
    assert x.grad.isfinite().all()
    ema.update(model)
    ema.model.load_state_dict(model.state_dict(), strict=True)
    fresh = train.MultiScaleSTFTDiscriminator(cfg.discriminator)
    fresh.load_state_dict(disc.state_dict(), strict=True)
    wav = torch.randn(1, 1, 5760)
    torch.testing.assert_close(fresh(wav), disc(wav), atol=1e-5, rtol=1e-4)


def test_last_peak_checkpoint_survives_decay_and_resumes(tmp_path, monkeypatch, capsys):
    cfg = small_cfg()
    cfg.discriminator.filters = 4
    monkeypatch.setattr(train, "MimiConfig", lambda: cfg)
    sf.write(tmp_path / "input.wav", torch.randn(24000).numpy() * .1, 24000)
    out = tmp_path / "run"
    base = ["train", "--data", str(tmp_path), "--no-distill", "--device", "cpu",
            "--num-workers", "0", "--batch-size", "1", "--segment-seconds", ".24",
            "--grad-clip", "1"]
    monkeypatch.setattr(sys, "argv", base + [
        "--out", str(out), "--steps", "4", "--schedule-steps", "4", "--decay-steps", "2",
        "--lr", ".0002", "--disc-lr", ".0004", "--save-every", "3", "--keep-step", "2",
    ])
    train.main()
    assert "Verified pre-decay checkpoint" in capsys.readouterr().out
    path = out / "step_2.pt"
    assert not path.samefile(out / "last.pt")
    saved = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    assert saved["step"] == 2 and {"model","ema","disc","head","cfg"} <= saved.keys()
    assert saved["cfg"].train.lr_factor(2) == 1 > saved["cfg"].train.lr_factor(3)
    final = torch.load(out / "last.pt", weights_only=False, mmap=True)
    assert final["step"] == 4
    for key, peak in (("opt_g", .0002), ("opt_d", .0004)):
        assert saved[key]["state"] and all(g["lr"] == peak for g in saved[key]["param_groups"])
        assert all(g["lr"] == pytest.approx(.1 * peak) for g in final[key]["param_groups"])
    branch = tmp_path / "branch"
    monkeypatch.setattr(sys, "argv", base + [
        "--out", str(branch), "--resume", str(path), "--steps", "3", "--schedule-steps", "6",
    ])
    train.main()
    resumed = torch.load(branch / "last.pt", weights_only=False, mmap=True)
    assert resumed["step"] == 3 and resumed["opt_g"]["param_groups"][0]["lr"] == .0002


def test_distillation_reaches_semantic_branch_even_when_decoder_bypasses_codes():
    cfg = small_cfg()
    cfg.train.quantization_rate = 0.
    model = train.MimiModel(cfg).train()
    head = train.DistillationHead()
    out = model(torch.randn(2, 1, 9600))
    predicted = head(out.semantic_latent)
    target = torch.randn_like(predicted, requires_grad=True)
    (cfg.loss.distill_weight * train.cosine_distillation_loss(predicted, target)).backward()
    semantic = model.quantizer.rvq_first
    for module in (model.encoder, semantic.input_proj, semantic.output_proj, head):
        assert any(p.grad is not None and p.grad.norm() > 0 for p in module.parameters())
    assert target.grad is None
    for module in (model.decoder, model.quantizer.rvq_rest):
        assert all(p.grad is None for p in module.parameters())


def test_min_train_seconds_applies_to_both_pools(tmp_path, monkeypatch, capsys):
    cfg = small_cfg()
    cfg.discriminator.filters = 4
    monkeypatch.setattr(train, "MimiConfig", lambda: cfg)
    for name in ("original", "extra"):
        folder = tmp_path / name
        folder.mkdir()
        for seconds in (2, 4):
            sf.write(folder / f"{seconds}.wav", torch.randn(24000 * seconds).numpy() * .1, 24000)
    monkeypatch.setattr(sys, "argv", [
        "train", "--data", str(tmp_path / "original"), "--mix-data", str(tmp_path / "extra"),
        "--out", str(tmp_path / "run"), "--device", "cpu", "--num-workers", "0", "--no-distill",
        "--min-train-seconds", "4", "--batch-size", "2", "--segment-seconds", ".24", "--steps", "1",
    ])
    train.main()
    assert "Mixing 1 original and 1 additional files" in capsys.readouterr().out
