"""Step 8 — Multi-scale STFT discriminator (MS-STFTD, from EnCodec).

Mimi uses the same discriminator as EnCodec: several 2D-conv discriminators,
each operating on the complex STFT (real & imag stacked as 2 channels) of the
waveform at a different resolution.

One STFT discriminator (per n_fft):
    spec = STFT(x, n_fft, hop, win, normalized=True)  -> complex [B, F, T]
    z    = cat([spec.real, spec.imag], dim=1)          -> [B, 2*C_in, T, F]   (note: time first)
    Conv2d(2 -> filters,      k=(3,9),                       pad same)    + LeakyReLU(0.2)
    for d in dilations (1,2,4):
        Conv2d(filters -> filters, k=(3,9), stride=(1,2), dilation=(d,1))  + LeakyReLU(0.2)
    Conv2d(filters -> filters, k=(3,3))                                     + LeakyReLU(0.2)
    Conv2d(filters -> 1,       k=(3,3))                                     -> logits
Return the logits AND every intermediate activation (for feature matching).

EnCodec doubles the channels with depth (filters * min(2**i, max_filters)) and
uses weight norm — TODO(verify) which variant you want.
"""

import torch
from torch import nn

from mimi.config import DiscriminatorConfig

FeatureMaps = list[torch.Tensor]


def _same_padding(kernel_size: tuple[int, int], dilation: tuple[int, int] = (1, 1)) -> tuple[int, int]:
    """'same' padding for an odd 2D kernel: ((k_t - 1) * d_t // 2, (k_f - 1) * d_f // 2)."""
    return tuple((k - 1) * d // 2 for k, d in zip(kernel_size, dilation))


class DiscriminatorSTFT(nn.Module):
    """One STFT sub-discriminator. [B, C_in, T] -> (logits [B, 1, T', F'], feature maps).

    CHOICE, TODO(verify): constant `filters` channels at every depth (EnCodec doubles them),
    and weight norm on every conv (as in EnCodec). The paper only says "multi-scale STFT
    discriminator" and points to the Audiocraft repository.
    """

    def __init__(
        self,
        filters: int,
        n_fft: int,
        hop_length: int,
        win_length: int,
        in_channels: int = 1,
        dilations: tuple[int, ...] = (1, 2, 4),
        kernel_size: tuple[int, int] = (3, 9),
        stride: tuple[int, int] = (1, 2),
        leaky_relu_slope: float = 0.2,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.in_channels = in_channels
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        self.activation = nn.LeakyReLU(leaky_relu_slope)
        wn = nn.utils.parametrizations.weight_norm

        spec_channels = 2 * in_channels  # real + imag
        convs = [wn(nn.Conv2d(spec_channels, filters, kernel_size, padding=_same_padding(kernel_size)))]
        for d in dilations:
            convs.append(wn(nn.Conv2d(
                filters, filters, kernel_size, stride=stride, dilation=(d, 1),
                padding=_same_padding(kernel_size, (d, 1)),
            )))
        convs.append(wn(nn.Conv2d(filters, filters, (3, 3), padding=(1, 1))))
        self.convs = nn.ModuleList(convs)
        self.conv_post = wn(nn.Conv2d(filters, 1, (3, 3), padding=(1, 1)))

    def _spectrogram(self, x: torch.Tensor) -> torch.Tensor:
        """[B, C, T] -> [B, 2C, T_frames, F]  (real & imag as channels, time before frequency)"""
        B, C, T = x.shape
        spec = torch.stft(
            x.reshape(B * C, T),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(x.dtype),
            normalized=True,
            center=False,  # CHOICE, TODO(verify): no centering padding (as in EnCodec's Spectrogram)
            return_complex=True,
        )                                                   # [B*C, F, T_frames] complex
        spec = spec.reshape(B, C, *spec.shape[-2:])         # [B, C, F, T_frames]
        z = torch.cat([spec.real, spec.imag], dim=1)        # [B, 2C, F, T_frames]
        return z.transpose(-1, -2)                          # [B, 2C, T_frames, F]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, FeatureMaps]:
        """x: [B, 1, T] -> (logits [B, 1, T', F'], feature maps)"""
        z = self._spectrogram(x)
        fmap: FeatureMaps = []
        for conv in self.convs:
            z = self.activation(conv(z))
            fmap.append(z)
        logits = self.conv_post(z)
        return logits, fmap


class MultiScaleSTFTDiscriminator(nn.Module):
    def __init__(self, cfg: DiscriminatorConfig):
        super().__init__()
        assert len(cfg.n_ffts) == len(cfg.hop_lengths) == len(cfg.win_lengths)
        self.n_ffts = cfg.n_ffts
        self.hop_lengths = cfg.hop_lengths
        self.win_lengths = cfg.win_lengths
        # nn.ModuleList, not a plain list: otherwise the sub-discriminators' weights are not
        # registered (not trained, not saved, not moved by .to(device)).
        self.discriminators = nn.ModuleList([
            DiscriminatorSTFT(
                filters=cfg.filters,
                n_fft=n_fft,
                hop_length=hop,
                win_length=win,
                in_channels=cfg.in_channels,
                dilations=cfg.dilations,
                kernel_size=cfg.kernel_size,
                stride=cfg.stride,
                leaky_relu_slope=cfg.leaky_relu_slope,
            )
            for n_fft, hop, win in zip(cfg.n_ffts, cfg.hop_lengths, cfg.win_lengths)
        ])

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[FeatureMaps]]:
        """Returns (list of logits, list of feature-map lists), one entry per scale."""
        logits = []
        features_map = []
        for discriminator in self.discriminators:
            logit,feature_map = discriminator(x)
            logits.append(logit)
            features_map.append(feature_map)
        return logits,features_map

