import torch

from mimi.config import DiscriminatorConfig
from mimi.losses.adversarial import discriminator_hinge_loss, feature_matching_loss, generator_hinge_loss
from mimi.losses.discriminator import MultiScaleSTFTDiscriminator
from mimi.losses.distillation import cosine_distillation_loss


def test_msstftd_outputs():
    disc = MultiScaleSTFTDiscriminator(DiscriminatorConfig())
    logits, fmaps = disc(torch.randn(2, 1, 24_000))
    assert len(logits) == len(fmaps) == 5
    assert all(len(f) > 0 for f in fmaps)


def test_hinge_losses():
    good = [torch.full((2, 1, 4, 4), 2.0)]
    bad = [torch.full((2, 1, 4, 4), -2.0)]
    assert discriminator_hinge_loss(good, bad).item() == 0.0     # D is perfect
    assert generator_hinge_loss(good).item() == 0.0             # G fools D
    assert generator_hinge_loss(bad).item() == 3.0


def test_feature_matching_zero_on_identical():
    f = [[torch.randn(2, 4, 8, 8) for _ in range(3)]]
    assert feature_matching_loss(f, f).item() == 0.0


def test_cosine_distillation():
    a = torch.randn(2, 10, 16)
    assert cosine_distillation_loss(a, a).abs().item() < 1e-6
    assert abs(cosine_distillation_loss(a, -a).item() - 2.0) < 1e-5
    assert cosine_distillation_loss(a, a[:, :8]).abs().item() < 1e-6  # crops to shortest T
