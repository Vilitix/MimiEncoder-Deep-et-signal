"""Step 4 — Learnt resampling between 25 Hz and 12.5 Hz.

The SEANet encoder outputs 25 Hz latents. Mimi then downsamples to 12.5 Hz
with a strided causal conv (kernel = 2*stride) before quantization, and the
decoder side upsamples back with a causal transposed conv.

Paper/reference detail to check: the upsampling conv is depthwise
(groups = dimension), the downsampling one is a regular conv. TODO(verify)
Paper §3.3.1 only says "a final 1D convolution with stride 2" (encoder) and
transposed convolutions for the decoder. NOT IN PAPER: kernel = 2*stride,
depthwise upsampling, bias=False, padding mode (constant zeros here).
"""

import torch
from torch import nn

from mimi.modules.conv import StreamableConv1d, StreamableConvTranspose1d


class ConvDownsample1d(nn.Module):
    """[B, D, T] -> [B, D, ceil(T / stride)]"""

    def __init__(self, stride: int, dimension: int, causal: bool = True):
        super().__init__()
        self.downsample = StreamableConv1d(dimension,dimension,kernel_size=2*stride,stride = stride,bias=False,causal=causal)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(x)


class ConvTrUpsample1d(nn.Module):
    """[B, D, T] -> [B, D, T * stride]"""

    def __init__(self, stride: int, dimension: int, causal: bool = True):
        super().__init__()
        self.upsample = StreamableConvTranspose1d(dimension, dimension, kernel_size=2*stride, stride=stride,groups=dimension, bias=False, causal=causal)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.upsample(x)

