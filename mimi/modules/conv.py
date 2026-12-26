"""Step 1 — Causal 1D convolutions.

Mimi must be streamable: the output at frame t may only depend on inputs <= t.
With a plain nn.Conv1d(padding=k//2), outputs "see the future". The fix is to
pad only on the LEFT by the full receptive field of the conv.

Key formulas:
    effective kernel size     k_eff = (k - 1) * dilation + 1
    total padding needed      p     = k_eff - stride
    causal                    pad (p, 0) on the left (+ extra right pad so the
                              last window is complete, see `get_extra_padding`)
For the transposed conv (decoder), a causal transposed conv produces
`k - stride` extra samples at the END that must be trimmed.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def get_extra_padding_for_conv1d(x: torch.Tensor, kernel_size: int, stride: int, padding_total: int) -> int:
    """Extra RIGHT padding so that the last conv window is full and the output
    length is exactly ceil(T / stride).
    """
    T = x.shape[-1]
    n_frames = (T - kernel_size + padding_total) / stride + 1
    ideal_length = (math.ceil(n_frames) - 1) * stride + (kernel_size - padding_total)
    return ideal_length - T


def pad1d(x: torch.Tensor, paddings: tuple[int, int], mode: str = "constant", value: float = 0.0) -> torch.Tensor:
    """F.pad wrapper on the last (time) dimension. Supports 'constant' and 'replicate'."""
    left, right = paddings
    assert left >= 0 and right >= 0, (left, right)
    if mode == "constant":
        return F.pad(x, (left, right), mode="constant", value=value)
    if mode == "replicate":
        return F.pad(x, (left, right), mode="replicate")
    raise ValueError(f"unsupported pad mode: {mode!r} (use 'constant' or 'replicate')")


def unpad1d(x: torch.Tensor, paddings: tuple[int, int]) -> torch.Tensor:
    """Remove `paddings = (left, right)` samples from the last dimension."""
    left, right = paddings
    assert left >= 0 and right >= 0, (left, right)
    assert left + right <= x.shape[-1], (left, right, x.shape[-1])
    end = x.shape[-1] - right
    return x[..., left:end]


class StreamableConv1d(nn.Module):
    """Conv1d with causal (or symmetric when causal=False) 'same'-like padding.

    Shapes:
        x:   [B, C_in, T]
        out: [B, C_out, ceil(T / stride)]
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        causal: bool = True,
        pad_mode: str = "constant",
    ):
        super().__init__()
        # CHOICE, TODO(verify): no weight norm. Paper §3.3.1 says the encoder uses
        # "Weight Normalization"; the skeleton says the released Mimi drops it. Not tested here.
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding=0,  # we pad manually in forward
        )
        self.causal = causal
        self.pad_mode = pad_mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        dilation = self.conv.dilation[0]
        k_eff = (kernel_size - 1) * dilation + 1
        padding_total = k_eff - stride
        extra = get_extra_padding_for_conv1d(x, k_eff, stride, padding_total)
        if self.causal:
            x = pad1d(x, (padding_total, extra), mode=self.pad_mode)
        else:
            right = padding_total // 2 + padding_total % 2  # right gets the odd sample
            left = padding_total - right
            x = pad1d(x, (left, right + extra), mode=self.pad_mode)
        return self.conv(x)


class StreamableConvTranspose1d(nn.Module):
    """ConvTranspose1d whose output is trimmed so that len(out) == len(in) * stride.

    Shapes:
        x:   [B, C_in, T]
        out: [B, C_out, T * stride]
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
        bias: bool = True,
        causal: bool = True,
    ):
        super().__init__()
        self.convtr = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            groups=groups,
            bias=bias,
        )
        self.causal = causal

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.convtr.kernel_size[0]
        stride = self.convtr.stride[0]
        padding_total = kernel_size - stride
        y = self.convtr(x)  # length (T - 1) * stride + kernel_size = T * stride + padding_total
        if self.causal:
            return unpad1d(y, (0, padding_total))
        right = padding_total // 2 + padding_total % 2
        left = padding_total - right
        return unpad1d(y, (left, right))
