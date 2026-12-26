import math

import pytest
import torch

from mimi.modules.conv import StreamableConv1d, StreamableConvTranspose1d
from tests.conftest import assert_causal


@pytest.mark.parametrize("k,s,d", [(7, 1, 1), (3, 1, 4), (8, 4, 1), (10, 5, 1), (4, 2, 1)])
@pytest.mark.parametrize("T", [960, 1001])
def test_conv_shape(k, s, d, T):
    conv = StreamableConv1d(3, 5, kernel_size=k, stride=s, dilation=d)
    y = conv(torch.randn(2, 3, T))
    assert y.shape == (2, 5, math.ceil(T / s))


@pytest.mark.parametrize("k,s", [(7, 1), (8, 4)])
def test_conv_is_causal(k, s):
    conv = StreamableConv1d(1, 1, kernel_size=k, stride=s).eval()
    x = torch.randn(1, 1, 400)
    # output frame j only sees input samples < (j+1)*s
    assert_causal(conv, x, t_in=200, t_out=200 // s)


@pytest.mark.parametrize("k,s", [(8, 4), (16, 8), (4, 2)])
def test_convtr_shape(k, s):
    conv = StreamableConvTranspose1d(4, 2, kernel_size=k, stride=s)
    y = conv(torch.randn(2, 4, 50))
    assert y.shape == (2, 2, 50 * s)


def test_convtr_is_causal():
    conv = StreamableConvTranspose1d(1, 1, kernel_size=8, stride=4).eval()
    x = torch.randn(1, 1, 100)
    assert_causal(conv, x, t_in=50, t_out=50 * 4)
