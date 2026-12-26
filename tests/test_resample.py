import torch

from mimi.modules.resample import ConvDownsample1d, ConvTrUpsample1d
from tests.conftest import assert_causal


def test_down_up_shapes():
    down, up = ConvDownsample1d(2, 32), ConvTrUpsample1d(2, 32)
    x = torch.randn(2, 32, 50)
    z = down(x)
    assert z.shape == (2, 32, 25)
    assert up(z).shape == x.shape


def test_downsample_causal():
    down = ConvDownsample1d(2, 8).eval()
    assert_causal(down, torch.randn(1, 8, 40), t_in=20, t_out=10)
