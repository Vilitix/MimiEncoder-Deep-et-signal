"""Step 2 — SEANet convolutional encoder / decoder.

Mimi's conv backbone is the SEANet used in SoundStream/EnCodec:

Encoder:
    Conv(k=7, C -> n_filters)
    for ratio in reversed(ratios)  (4, 5, 6, 8):
        n_residual_layers x ResnetBlock(dim=mult*n_filters, dilations=[base**j])
        ELU
        Conv(k=2*ratio, stride=ratio, mult*n_filters -> 2*mult*n_filters)   # downsample
        mult *= 2
    ELU
    Conv(k=last_kernel_size, mult*n_filters -> dimension)

Decoder: mirror image, with StreamableConvTranspose1d(k=2*ratio, stride=ratio)
and channels halving at each stage, ending with Conv(k=last_kernel_size, -> channels).

Questions to answer for yourself:
  - Total stride of the encoder? (-> 960 samples per latent frame = 25 Hz at 24 kHz)
  - What is the receptive field of the encoder? (compute it, it matters for streaming)
  - Why kernel = 2*stride for the down/up-sampling convs?
"""

import torch
from torch import nn

from mimi.config import SEANetConfig
from mimi.modules.conv import StreamableConv1d, StreamableConvTranspose1d


class SEANetResnetBlock(nn.Module):
    """Residual block:  x + Block(x), with
        Block = [ELU, Conv(k=kernel_sizes[0], dim -> dim//compress, dilation=d0),
                 ELU, Conv(k=kernel_sizes[1]=1, dim//compress -> dim)]
    and the skip being identity (true_skip=True) or a 1x1 conv.

    Shapes: [B, dim, T] -> [B, dim, T]
    """

    def __init__(
        self,
        dim: int,
        kernel_sizes: tuple[int, int] = (3, 1),
        dilations: tuple[int, int] = (1, 1),
        compress: int = 2,
        causal: bool = True,
        pad_mode: str = "constant",
        true_skip: bool = True,
    ):
        super().__init__()
        hidden = dim // compress
        self.block = nn.Sequential(
            nn.ELU(),
            StreamableConv1d(dim, hidden, kernel_size=kernel_sizes[0], dilation=dilations[0],
                             causal=causal, pad_mode=pad_mode),
            nn.ELU(),
            StreamableConv1d(hidden, dim, kernel_size=kernel_sizes[1], dilation=dilations[1],
                             causal=causal, pad_mode=pad_mode),
        )
        if true_skip:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = StreamableConv1d(dim, dim, kernel_size=1, causal=causal, pad_mode=pad_mode)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + self.shortcut(x)


class SEANetEncoder(nn.Module):
    """[B, channels, T] -> [B, dimension, T / hop_length]"""

    def __init__(self, cfg: SEANetConfig):
        super().__init__()
        self.cfg = cfg
        conv_kw = dict(causal=cfg.causal, pad_mode=cfg.pad_mode)
        layers = [StreamableConv1d(cfg.channels, cfg.n_filters, cfg.kernel_size, **conv_kw)]
        mult = 1
        for ratio in reversed(cfg.ratios):  # 4, 5, 6, 8
            dim = mult * cfg.n_filters
            for j in range(cfg.n_residual_layers):
                layers.append(SEANetResnetBlock(
                    dim,
                    kernel_sizes=(cfg.residual_kernel_size, 1),
                    dilations=(cfg.dilation_base ** j, 1),
                    compress=cfg.compress,
                    true_skip=cfg.true_skip,
                    **conv_kw,
                ))
            layers.append(nn.ELU())
            layers.append(StreamableConv1d(dim, 2 * dim, kernel_size=2 * ratio, stride=ratio, **conv_kw))
            mult *= 2
        layers += [
            nn.ELU(),
            StreamableConv1d(mult * cfg.n_filters, cfg.dimension, cfg.last_kernel_size, **conv_kw),
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class SEANetDecoder(nn.Module):
    """[B, dimension, T'] -> [B, channels, T' * hop_length]"""

    def __init__(self, cfg: SEANetConfig):
        super().__init__()
        self.cfg = cfg
        conv_kw = dict(causal=cfg.causal, pad_mode=cfg.pad_mode)
        mult = 2 ** len(cfg.ratios)
        layers = [StreamableConv1d(cfg.dimension, mult * cfg.n_filters, cfg.kernel_size, **conv_kw)]
        for ratio in cfg.ratios:  # 8, 6, 5, 4
            dim = mult * cfg.n_filters
            layers.append(nn.ELU())
            layers.append(StreamableConvTranspose1d(
                dim, dim // 2, kernel_size=2 * ratio, stride=ratio, causal=cfg.causal,
            ))
            for j in range(cfg.n_residual_layers):
                layers.append(SEANetResnetBlock(
                    dim // 2,
                    kernel_sizes=(cfg.residual_kernel_size, 1),
                    dilations=(cfg.dilation_base ** j, 1),
                    compress=cfg.compress,
                    true_skip=cfg.true_skip,
                    **conv_kw,
                ))
            mult //= 2
        layers += [
            nn.ELU(),
            StreamableConv1d(cfg.n_filters, cfg.channels, cfg.last_kernel_size, **conv_kw),
        ]
        # CHOICE, TODO(verify): no final tanh. NOT IN PAPER (EnCodec has an optional one).
        self.model = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.model(z)
