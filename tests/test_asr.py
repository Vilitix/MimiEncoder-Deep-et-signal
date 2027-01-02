import random
from types import SimpleNamespace

import torch

from mimi.losses.asr import RecognitionLoss, greedy_targets
from scripts.score_codec import wer_panel
from scripts.wer_pilot import ARMS, train_command


def test_greedy_targets():
    ids = torch.tensor([[2, 2, 0, 2, 1, 0], [0, 0, 0, 0, 0, 0], [1, 0, 0, 2, 2, 2]])
    labels, lengths = greedy_targets(ids, 0)
    assert labels.tolist() == [2, 2, 1, 1, 2]
    assert lengths.tolist() == [3, 0, 2]


class ToyRecognizer(torch.nn.Module):
    config = SimpleNamespace(pad_token_id=0)

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        return SimpleNamespace(logits=torch.stack((torch.zeros_like(x), x * self.scale), -1))


def test_ctc_only_backpropagates_through_reconstruction():
    teacher = ToyRecognizer()
    loss = RecognitionLoss(teacher, 16000).train()
    assert not teacher.training and not teacher.scale.requires_grad
    clean = torch.tensor([[[1., -1., 1., -1.]], [[0., 0., 0., 0.]]], requires_grad=True)
    decoded = torch.tensor([[[-1., 0., 2., -1.]], [[1., 0., 1., 0.]]], requires_grad=True)
    value = loss(clean, decoded)
    assert value.isfinite() and value > 0
    value.backward()
    assert clean.grad is None and teacher.scale.grad is None
    assert decoded.grad[0].norm() > 0 and decoded.grad[1].norm() == 0
    assert loss(clean[1:], decoded[1:]).item() == 0


def test_wer_confirmation_excludes_monitor_clips():
    paths = list(range(2703))
    assert wer_panel(paths) == random.Random(42).sample(paths, 32)
    extra = wer_panel(paths, extra=True)
    assert len(set(extra)) == 200 and set(extra).isdisjoint(wer_panel(paths))
    assert extra == wer_panel(paths, extra=True)


def test_pilot_only_changes_recognition_weight(tmp_path):
    commands = []
    for arm, weight in ARMS.items():
        args = train_command(tmp_path / arm, weight)
        assert args[args.index("--steps") + 1] == "103000"
        assert args.pop(args.index("--out") + 1) == str(tmp_path / arm)
        assert float(args.pop(args.index("--asr-weight") + 1)) == weight
        commands.append(args)
    assert ARMS["control"] == 0 < ARMS["ctc"]
    assert commands[0] == commands[1]
