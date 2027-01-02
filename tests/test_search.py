import json
from types import SimpleNamespace

import pytest
import torch

from scripts import search, train
from tests.test_model import small_cfg


def test_accumulation_replays_generator_and_steps_once():
    cfg = small_cfg()
    cfg.discriminator.filters = 4
    model = train.MimiModel(cfg)
    head = train.DistillationHead()
    disc = train.MultiScaleSTFTDiscriminator(cfg.discriminator)
    g, d = train.build_optimizers(model, head, disc, cfg)
    calls = []
    def record(module, inputs, out):
        calls.append((out.wav_hat.detach().clone(), out.codes.clone()))
    model.register_forward_hook(record)
    waves = [torch.randn(1, 1, 5760) for _ in range(2)]
    counts = torch.zeros(8, cfg.quantizer.bins, dtype=torch.long)
    stats = train.train_step(waves, model, head, None, disc, g, d, cfg, 1., counts)
    assert len(calls) == 4
    for i in range(2):
        torch.testing.assert_close(calls[i], calls[i + 2])
    assert counts[0].sum() == 6
    assert stats["grad_norm/g"] > 0 and stats["grad_norm/d"] > 0
    for opt in (g, d):
        assert {int(v["step"]) for v in opt.state.values()} == {1}


def test_panel_score():
    r = dict(clips=["a"], bitrate_kbps=1.1, metrics=dict(stoi_clips=1, visqol_moslqo_clips=1,
                                                       stoi=.6, visqol_moslqo=3))
    assert search.score(r, ["a"]) == pytest.approx(.55)
    with pytest.raises(ValueError):
        search.score(r, ["b"])
    r["metrics"]["stoi_clips"] = 0
    with pytest.raises(ValueError):
        search.score(r, ["a"])


def test_halving_equal_audio_and_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "search"
    def save(directory, step, n, base):
        path = directory / search.RATE
        path.mkdir(parents=True, exist_ok=True)
        metrics = dict(stoi_clips=n, visqol_moslqo_clips=n, stoi=base, visqol_moslqo=2,
                       wavlm_cosine=.4, mr_stft=2, log_mel=3)
        metrics["perplexity/q7"] = 20
        (path / f"metrics_{step:07d}.json").write_text(json.dumps({
            "clips": [f"{n}_{i}" for i in range(n)], "step": step, "bitrate_kbps": 1.1, "metrics": metrics,
        }))
    save(tmp_path / "runs/kyutai", 0, 16, .95)
    updates = []
    def run(cmd, **kwargs):
        def arg(key):
            return cmd[cmd.index(key)+1]
        directory = search.Path(arg("--out"))
        if "scripts.train" in cmd:
            k = int(arg("--accum-steps"))
            budget = int(arg("--steps")) * k
            assert int(arg("--warmup-steps")) * k == 1000
            assert int(arg("--val-every")) * k == 500
            assert ("--resume" in cmd) == (budget > 5000)
            updates.append(budget)
            (directory / "last.pt").write_text(str(budget // k))
            for s in (budget - 1000, budget - 500, budget):
                save(directory, s // k, 16, .5 + k / 12)
        else:
            step = int(search.Path(arg("--checkpoint")).read_text()) if "--checkpoint" in cmd else 0
            save(directory, step, 64, .75)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(search.subprocess, "run", run)
    search.search(root)
    search.search(root)
    assert updates == [5000]*7 + [10000]*3 + [25000]*2
    assert "Confirmation on 64" in (root / "summary.md").read_text()


@pytest.mark.parametrize("leading", [50000, 100000])
def test_extension_promotes_one_arm(tmp_path, monkeypatch, leading):
    from scripts import extend

    monkeypatch.chdir(tmp_path)
    manifest = tmp_path / "data/extension/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}")
    stages = []
    def report(directory, step):
        best = extend.TRIALS[leading] in directory.parts
        return dict(clips=["a"], bitrate_kbps=1.1, metrics=dict(
            stoi_clips=1, visqol_moslqo_clips=1, stoi=.85 if best else .78, visqol_moslqo=3.5))
    monkeypatch.setattr(extend, "read_metrics", report)
    monkeypatch.setattr(extend, "evaluate", lambda ckpt, out, step, **kw: report(out, step))
    monkeypatch.setattr(extend, "run_stage", lambda s, budget: stages.append((s, budget)))
    extend.main()
    assert stages == [(50000, 5000), (100000, 5000), (leading, 68000)]
    selection = json.loads((extend.ROOT / "selection.json").read_text())
    assert selection["final_step"] == leading + 68000
    for start in extend.TRIALS:
        first = extend.train_args(start, 5000, 0)
        second = extend.train_args(start, 68000, 5000)
        assert str(start + 55000) in second
        assert second[second.index("--decay-steps") + 1] == "13000"
        initial, resumed = extend.stage_commands(start, 5000, 0)
        assert initial[initial.index("--steps") + 1] == str(start + 1000)
        assert resumed[resumed.index("--data-seed") + 1] == "20262230"
        assert list(extend.stage_commands(start, 5000, 1000)) == [resumed]
        for args in (first, second):
            assert "--cudnn-benchmark" in args
            assert args[args.index("--compile-transformers") + 1] == "default"
        assert first[first.index("--data-seed")+1] == "20261230"
        assert first[first.index("--schedule-steps")+1] == second[second.index("--steps")+1]
        assert second[second.index("--resume")+1].endswith("/last.pt")
