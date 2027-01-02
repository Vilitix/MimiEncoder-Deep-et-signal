import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mimi.abx import dtw, within_error
from mimi.speech_metrics import MOSNet, word_errors
from scripts.listening import build_page
from scripts.score_codec import reconstruct, report
from scripts.watch_metrics import capture, schedule


def test_abx_ties_and_speaker_context_isolation():
    items = ["a 0 .16 AA K T 1", "x 0 .16 AA K T 1", "b 0 .16 EH K T 1",
             "c 0 .16 EH K T 2", "d 0 .16 EH K P 1"]
    codes = {k: [0] for k in "axbcd"}
    distances = 1 - np.eye(2)
    assert within_error(items, codes, distances)["error_pct"] == 50
    codes["b"] = [1]
    result = within_error(items, codes, distances)
    assert result["error_pct"] == 0
    assert result["trials"] == 2
    assert result["contrasts"] == 1
    assert dtw([0, 0, 1], [0, 1], distances) == 0
    assert dtw([1], [1, 0], distances) == .5


def test_abx_rejects_missing_positives():
    with pytest.raises(ValueError, match="No within-speaker"):
        within_error(["a 0 .16 A K T 1"], {"a": [1]}, np.eye(2))


def test_wer_insertions_can_exceed_word_count():
    assert word_errors("Cat.", "cat cat cat") == (2, 1)
    assert word_errors("A small cat", "a big cat") == (1, 3)


def test_reports_median_and_tensorboard(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    rows = [dict(words=2, reference_errors=0, recon_errors=n) for n in (1, 0, 50)]
    report(tmp_path, 5000, "test", "wer", {}, clips=rows)
    data = json.loads((tmp_path / "wer_0005000.json").read_text())
    assert data["metrics"]["recon_median_utterance_pct"] == 50
    events = EventAccumulator(str(tmp_path / "tb")).Reload()
    assert events.Scalars("extended/wer/recon_median_utterance_pct")[0].step == 5000


def test_schedule_and_ema_only_capture(tmp_path):
    assert schedule(500) == []
    assert schedule(36000) == ["mosnet"]
    assert schedule(40000) == ["quality", "wer", "abx_quick"]
    assert "abx_full" in schedule(50000)
    assert "listening" in schedule(100000)
    assert schedule(168000) == ["mosnet"]
    assert schedule(168000, final_step=168000) == schedule(100000)
    ckpt = tmp_path / "last.pt"
    torch.save(dict(step=36000, ema=torch.ones(2), cfg={}, opt_g={}), ckpt)
    assert capture(ckpt, tmp_path, 36000) == 36000
    snapshot = torch.load(tmp_path / ".pending_ema_0036000.pt", weights_only=True)
    assert set(snapshot) == {"step", "ema", "cfg"}
    assert "opt_g" in torch.load(ckpt, weights_only=True)


def test_reconstruction_pad_and_trim():
    class Identity:
        def encode(self, x):
            assert x.shape == (1, 1, 3840)
            return x

        def decode(self, x):
            return x

    wav = torch.rand(1921)
    assert torch.equal(wav, reconstruct(Identity(), wav))


def test_listening_panel_rejects_changed_clips(tmp_path):
    out, official = tmp_path / "local", tmp_path / "official"
    for target, step in [(out, 25000), (official, 0)]:
        target.mkdir()
        (target / f"listening_{step:07d}.json").write_text(json.dumps(dict(step=step, clips=["a"])))
    build_page(out, official)
    assert "Step 25000" in (out / "listen.html").read_text()
    (out / "listening_0050000.json").write_text(json.dumps(dict(step=50000, clips=["b"])))
    with pytest.raises(ValueError, match="Unmatched"):
        build_page(out, official)


def test_mosnet_batch_consistency_if_cached():
    pytest.importorskip("h5py")
    path = Path("data/metrics/cnn_blstm.h5")
    if not path.exists():
        pytest.skip("Optional MOSNet weights are not installed")
    net = MOSNet(path)
    wav = torch.randn(2, 16000) * .1
    scores = net(wav)
    assert scores.shape == (2,)
    torch.testing.assert_close(scores[0], net(wav[:1])[0], atol=1e-5, rtol=1e-5)


def test_backfill_replays_newer_mosnet_points(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    report(tmp_path, 36000, "new", "mosnet", {"mosnet": 3.4})
    report(tmp_path, 25000, "old", "quality", {"mosnet": 3.2, "utmos": 3.0})
    events = EventAccumulator(str(tmp_path / "tb")).Reload()
    assert [point.step for point in events.Scalars("extended/quality/mosnet")][-2:] == [25000, 36000]
    assert [point.step for point in events.Scalars("extended/quality/utmos")] == [25000]
