"""Step 7 — The full Mimi codec.

    wav -> SEANetEncoder -> encoder_transformer -> downsample (25->12.5 Hz)
        -> SplitRVQ -> upsample (12.5->25 Hz) -> decoder_transformer -> SEANetDecoder -> wav_hat

"Quantization rate" trick (§3.3): during training, quantization is applied to
only 50% of the sequences in the batch. For the other 50%, the *unquantized*
latent goes to the decoder (so the decoder learns from clean latents too).
Implement it per-sequence with a mask:
    mask = (rand(B) < quantization_rate)[:, None, None]
    z_dec = where(mask, z_quantized, z_unquantized)
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from mimi.config import MimiConfig
from mimi.modules import ConvDownsample1d, ConvTrUpsample1d, ProjectedTransformer, SEANetDecoder, SEANetEncoder
from mimi.quantization import SplitResidualVectorQuantizer


@dataclass
class MimiOutput:
    wav_hat: torch.Tensor            # [B, 1, T]
    codes: torch.Tensor              # [B, n_q, T_frames]
    commit_loss: torch.Tensor        # scalar
    semantic_latent: torch.Tensor    # [B, 512, T_frames] output of the semantic VQ (for distillation)
    bandwidth: torch.Tensor | None = None


class MimiModel(nn.Module):
    def __init__(self, cfg: MimiConfig):
        super().__init__()
        self.cfg = cfg
        dim = cfg.seanet.dimension  # 512
        stride = cfg.downsample_stride  # 2
        self.encoder = SEANetEncoder(cfg.seanet)
        self.encoder_transformer = ProjectedTransformer(dim, dim, cfg.transformer)
        self.downsample = ConvDownsample1d(stride=stride, dimension=dim, causal=cfg.seanet.causal)
        self.quantizer = SplitResidualVectorQuantizer(cfg.quantizer)
        self.upsample = ConvTrUpsample1d(stride=stride, dimension=dim, causal=cfg.seanet.causal)
        self.decoder_transformer = ProjectedTransformer(dim, dim, cfg.transformer)
        self.decoder = SEANetDecoder(cfg.seanet)

    @property
    def frame_size(self) -> int:
        """Samples per 12.5 Hz frame (1920)."""
        return self.cfg.seanet.hop_length * self.cfg.downsample_stride

    def _pad_to_frame(self, wav: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Right-pad wav so its length is a multiple of frame_size. Return (padded, original_length)."""
        length = wav.shape[-1]
        extra = (-length) % self.frame_size
        if extra:
            wav = F.pad(wav, (0, extra))  # zeros after the end: does not break causality
        return wav, length

    def _to_latent(self, wav: torch.Tensor) -> torch.Tensor:
        """[B,1,T] -> [B,512,T/1920]  (encoder + transformer + downsample, no quantization)"""
        z = self.encoder(wav)                # [B, 512, T/960]   25 Hz
        z = self.encoder_transformer(z)      # [B, 512, T/960]   25 Hz
        return self.downsample(z)            # [B, 512, T/1920]  12.5 Hz

    def _from_latent(self, z: torch.Tensor) -> torch.Tensor:
        """[B,512,T/1920] -> [B,1,T]  (upsample + transformer + decoder)"""
        z = self.upsample(z)                 # [B, 512, T/960]   25 Hz
        z = self.decoder_transformer(z)
        return self.decoder(z)               # [B, 1, T]

    @torch.no_grad()
    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """[B,1,T] -> codes [B, n_q, T/1920]"""
        wav, _ = self._pad_to_frame(wav)
        return self.quantizer.encode(self._to_latent(wav))

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """codes [B, n_q, T'] -> wav [B,1,T'*1920]"""
        return self._from_latent(self.quantizer.decode(codes))

    def forward(self, wav: torch.Tensor) -> MimiOutput:
        """Training forward pass: pad, encode to latent, quantize, apply the 50% quantization-rate
        mask in training, decode, crop back to the original length."""
        wav, length = self._pad_to_frame(wav)
        z = self._to_latent(wav)
        q_res, semantic = self.quantizer(z, self.cfg.frame_rate)

        z_dec = q_res.x
        if self.training and self.cfg.train.quantization_rate < 1.0:
            # Per sequence: quantized latent with probability quantization_rate, else the clean one.
            # CHOICE, TODO(verify): the commitment loss and the semantic latent are still computed
            # on all sequences, including the ones whose quantized latent is not used.
            B = z.shape[0]
            mask = (torch.rand(B, device=z.device) < self.cfg.train.quantization_rate)[:, None, None]
            z_dec = torch.where(mask, q_res.x, z)

        wav_hat = self._from_latent(z_dec)[..., :length]
        return MimiOutput(
            wav_hat=wav_hat,
            codes=q_res.codes,
            commit_loss=q_res.penalty,
            semantic_latent=semantic,
            bandwidth=q_res.bandwidth,
        )
