"""Step 9 — GAN losses.

Hinge loss (as in EnCodec / SoundStream), K = number of discriminators:

  Discriminator:  L_D = 1/K sum_k [ mean(relu(1 - D_k(x))) + mean(relu(1 + D_k(x_hat))) ]
  Generator:      L_G = 1/K sum_k   mean(relu(1 - D_k(x_hat)))

Feature matching (relative L1), L = layers of discriminator k:

  L_feat = 1/(K L) sum_k sum_l  || D_k^l(x) - D_k^l(x_hat) ||_1 / mean(|D_k^l(x)|)

Mimi trains the generator with L_G + L_feat (+ commitment + distillation)
and NO reconstruction loss (§3.3) — read the ablation to see what this changes.
"""

import functools

import torch
import torch.nn.functional as F

from mimi.losses.discriminator import FeatureMaps


def discriminator_hinge_loss(logits_real: list[torch.Tensor], logits_fake: list[torch.Tensor]) -> torch.Tensor:
    """Remember: logits_fake must come from x_hat.detach() when training D.

    One list entry per discriminator (K of them); each entry is a logits tensor of any shape.
    """
    assert len(logits_real) == len(logits_fake) > 0
    losses = [
        F.relu(1 - real).mean() + F.relu(1 + fake).mean()
        for real, fake in zip(logits_real, logits_fake)
    ]
    return torch.stack(losses).mean()


def generator_hinge_loss(logits_fake: list[torch.Tensor]) -> torch.Tensor:
    assert len(logits_fake) > 0
    return torch.stack([F.relu(1 - fake).mean() for fake in logits_fake]).mean()


def feature_matching_loss(fmaps_real: list[FeatureMaps], fmaps_fake: list[FeatureMaps]) -> torch.Tensor:
    """Real feature maps should be detached (they are targets).

    Relative L1: for each discriminator k and layer l, mean|real - fake| / mean|real|,
    averaged over all (k, l).
    """
    assert len(fmaps_real) == len(fmaps_fake) > 0
    losses = []
    for layers_real, layers_fake in zip(fmaps_real, fmaps_fake):
        assert len(layers_real) == len(layers_fake)
        for real, fake in zip(layers_real, layers_fake):
            real = real.detach()
            losses.append(F.l1_loss(fake, real) / real.abs().mean().clamp(min=1e-8))
    return torch.stack(losses).mean()


# Optional (ablation in the paper): reconstruction losses.
def l1_waveform_loss(x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(x_hat, x)


@functools.lru_cache(maxsize=None)
def _mel_transform(n_fft: int, sample_rate: int, n_mels: int):
    import torchaudio  # imported lazily: only needed for the reconstruction-loss ablation

    return torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        win_length=n_fft,
        hop_length=n_fft // 4,
        n_mels=n_mels,
        power=1.0,
        center=False,
        normalized=False,
    )


def multi_scale_mel_loss(x: torch.Tensor, x_hat: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """L1 + L2 on log-mel spectrograms over several window sizes 2^5..2^11 (EnCodec).

    CHOICE, TODO(verify): 64 mel bands (only n_fft//6 for windows below 512, at 24 kHz,
    so no mel filter is empty), hop = n_fft/4, log(clamp(1e-5)), L1 and L2 weighted equally.
    """
    losses = []
    for i in range(5, 12):
        n_fft = 2 ** i
        n_mels = min(64, n_fft // 6)  # fewer bands for small windows, else some mel filters are empty
        mel = _mel_transform(n_fft, sample_rate, n_mels).to(x.device)
        s_x = torch.log(mel(x).clamp(min=1e-5))
        s_hat = torch.log(mel(x_hat).clamp(min=1e-5))
        losses.append(F.l1_loss(s_hat, s_x) + F.mse_loss(s_hat, s_x))
    return torch.stack(losses).mean()
