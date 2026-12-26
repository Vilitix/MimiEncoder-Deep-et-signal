"""Step 6 — Residual VQ and Mimi's Split RVQ.

RVQ (SoundStream): quantize x with VQ_1, quantize the residual x - q_1 with
VQ_2, etc.  q = sum_i q_i.  Codes: [B, n_q, T].

Quantizer dropout (SoundStream): during training, sample n_q uniformly in
[1, Q] per batch (or per sample) and only use the first n_q levels, so that
the model works at several bitrates.

Split RVQ (Mimi, §3.3): the semantic information distilled from WavLM was
found to hurt the acoustic quality when forced into the first level of a
single RVQ. So Mimi uses TWO quantizers IN PARALLEL on the same latent:
    - a plain VQ (1 level) — the "semantic" codebook, target of distillation
    - an RVQ with Q-1 levels — the "acoustic" codebooks
Both quantize the SAME input (not residual of each other!) and their
outputs are SUMMED.  Codes are concatenated: [semantic, acoustic_1, ..., acoustic_7].

Question for you: why does this work better than residual-after-semantic?
"""

import math

import torch
from torch import nn

from mimi.config import QuantizerConfig
from mimi.quantization.codebook import QuantizedResult, VectorQuantization


class ResidualVectorQuantization(nn.Module):
    """The core residual loop over a list of VectorQuantization layers (all in conv layout)."""

    def __init__(self, num_quantizers: int, **vq_kwargs):
        super().__init__()
        self.layers = nn.ModuleList([VectorQuantization(**vq_kwargs) for _ in range(num_quantizers)])

    def forward(self, x: torch.Tensor, n_q: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: [B, D, T]
        Returns:
            quantized_out: [B, D, T]   sum of the n_q quantized residuals
            codes:         [B, n_q, T]
            loss:          scalar, mean of commitment losses over levels

        Each level's output is detached before the residual update, and a single
        straight-through is applied on the total: the gradient goes to x in one clean
        path instead of through the residual chain. Each codebook still learns via its
        EMA, and each projection via its commitment loss.
        """
        n_q = len(self.layers) if n_q is None else n_q
        residual = x
        quantized_out = torch.zeros_like(x)
        all_codes, all_losses = [], []
        for layer in self.layers[:n_q]:
            q, codes, loss = layer(residual)
            q = q.detach()
            residual = residual - q
            quantized_out = quantized_out + q
            all_codes.append(codes)
            all_losses.append(loss)
        if self.training:
            quantized_out = x + (quantized_out - x).detach()
        codes = torch.stack(all_codes, dim=1)
        loss = torch.stack(all_losses).mean()
        return quantized_out, codes, loss

    def encode(self, x: torch.Tensor, n_q: int | None = None) -> torch.Tensor:
        """[B, D, T] -> [B, n_q, T]"""
        n_q = len(self.layers) if n_q is None else n_q
        residual = x
        all_codes = []
        for layer in self.layers[:n_q]:
            codes = layer.encode(residual)
            residual = residual - layer.decode(codes)
            all_codes.append(codes)
        return torch.stack(all_codes, dim=1)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """[B, n_q, T] -> [B, D, T]  (sum of each level's decoding)"""
        out = None
        for i in range(codes.shape[1]):
            q = self.layers[i].decode(codes[:, i])
            out = q if out is None else out + q
        return out


class ResidualVectorQuantizer(nn.Module):
    """RVQ + input/output projections (D_in=512 -> codebook dim 256 -> 512) + quantizer dropout.

    In Mimi the 512->256 projection is done ONCE here (shared by all levels),
    as a 1x1 conv, rather than per level. TODO(verify against the reference).
    """

    def __init__(
        self,
        dimension: int,
        input_dimension: int,
        output_dimension: int,
        n_q: int,
        bins: int,
        q_dropout: bool = False,
        **codebook_kwargs,
    ):
        super().__init__()
        self.n_q = n_q
        self.q_dropout = q_dropout
        self.dimension = dimension
        self.bins = bins
        self.input_proj = (
            nn.Identity() if input_dimension == dimension
            else nn.Conv1d(input_dimension, dimension, kernel_size=1, bias=False)
        )
        self.output_proj = (
            nn.Identity() if output_dimension == dimension
            else nn.Conv1d(dimension, output_dimension, kernel_size=1, bias=False)
        )
        self.vq = ResidualVectorQuantization(
            num_quantizers=n_q, dim=dimension, codebook_size=bins, **codebook_kwargs,
        )

    def forward(self, x: torch.Tensor, frame_rate: float) -> QuantizedResult:
        """x: [B, input_dimension, T] -> QuantizedResult(x=[B, output_dimension, T], codes=[B, n_q', T])
        In training with q_dropout: n_q' ~ Uniform{1..n_q}.
        bandwidth = n_q' * log2(bins) * frame_rate / 1000.
        """
        n_q = self.n_q
        if self.training and self.q_dropout:
            # CHOICE, TODO(verify): one n_q per batch (not per sample). Paper only says
            # "we use quantizer dropout"; the sampling distribution is NOT IN PAPER.
            n_q = int(torch.randint(1, self.n_q + 1, (1,)).item())
        z = self.input_proj(x)
        quantized, codes, penalty = self.vq(z, n_q=n_q)
        bw = torch.tensor(n_q * math.log2(self.bins) * frame_rate / 1000, device=x.device)
        return QuantizedResult(x=self.output_proj(quantized), codes=codes, bandwidth=bw, penalty=penalty)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """[B, input_dimension, T] -> [B, n_q, T]"""
        return self.vq.encode(self.input_proj(x), n_q=self.n_q)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """[B, n_q', T] -> [B, output_dimension, T]"""
        return self.output_proj(self.vq.decode(codes))


class SplitResidualVectorQuantizer(nn.Module):
    """Mimi's quantizer: semantic VQ  ||  acoustic RVQ, outputs summed.

    Attributes you will need from outside:
        self.rvq_first : ResidualVectorQuantizer with n_q_semantic (=1) level, NO quantizer dropout
        self.rvq_rest  : ResidualVectorQuantizer with n_q - n_q_semantic levels, with quantizer dropout
    The distillation loss (mimi/losses/distillation.py) is applied on the output
    of self.rvq_first.

    CHOICE, TODO(verify): rvq_first and rvq_rest each have their OWN 512->256 / 256->512
    projections. Paper §3.3.2 does not say whether they are shared.
    """

    def __init__(self, cfg: QuantizerConfig):
        super().__init__()
        self.cfg = cfg
        assert 0 < cfg.n_q_semantic < cfg.n_q
        self.n_q_semantic = cfg.n_q_semantic
        codebook_kwargs = dict(
            decay=cfg.decay,
            epsilon=cfg.epsilon,
            threshold_usage_ratio=cfg.threshold_usage_ratio,
            kmeans_init=cfg.kmeans_init,
            kmeans_iters=cfg.kmeans_iters,
        )
        common = dict(
            dimension=cfg.dimension,
            input_dimension=cfg.input_dimension,
            output_dimension=cfg.input_dimension,
            bins=cfg.bins,
            **codebook_kwargs,
        )
        self.rvq_first = ResidualVectorQuantizer(n_q=cfg.n_q_semantic, q_dropout=False, **common)
        self.rvq_rest = ResidualVectorQuantizer(
            n_q=cfg.n_q - cfg.n_q_semantic, q_dropout=cfg.quantizer_dropout, **common,
        )

    def forward(self, x: torch.Tensor, frame_rate: float) -> tuple[QuantizedResult, torch.Tensor]:
        """x: [B, 512, T]
        Returns:
            result:             QuantizedResult with x = semantic_q + acoustic_q, codes = cat(...)
            semantic_quantized: [B, 512, T] output of rvq_first alone (for the distillation loss)
        """
        first = self.rvq_first(x, frame_rate)   # both quantize the SAME input, in parallel
        rest = self.rvq_rest(x, frame_rate)
        n_first, n_rest = first.codes.shape[1], rest.codes.shape[1]
        # CHOICE, TODO(verify): commitment penalty averaged over all levels used.
        penalty = (first.penalty * n_first + rest.penalty * n_rest) / (n_first + n_rest)
        result = QuantizedResult(
            x=first.x + rest.x,
            codes=torch.cat([first.codes, rest.codes], dim=1),
            bandwidth=first.bandwidth + rest.bandwidth,
            penalty=penalty,
        )
        return result, first.x

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 512, T] -> [B, n_q, T]"""
        return torch.cat([self.rvq_first.encode(x), self.rvq_rest.encode(x)], dim=1)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """[B, n_q', T] -> [B, 512, T]  (n_q' may be < n_q: only the first acoustic levels)"""
        out = self.rvq_first.decode(codes[:, : self.n_q_semantic])
        if codes.shape[1] > self.n_q_semantic:
            out = out + self.rvq_rest.decode(codes[:, self.n_q_semantic:])
        return out
