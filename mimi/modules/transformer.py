"""Step 3 — The Transformer bottleneck.

Paper §3.3: Mimi adds Transformer modules in the bottleneck, one right after
the SEANet encoder (before quantization) and one right before the SEANet
decoder. Each: 8 layers, 8 heads, RoPE, causal, local attention over 250
frames (10 s at 25 Hz), GELU, d_model 512, FFN 2048, LayerScale init 0.01.

Pre-norm layer:
    x = x + LayerScale_1( SelfAttn( Norm_1(x) ) )
    x = x + LayerScale_2( FFN( Norm_2(x) ) )
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from mimi.config import TransformerConfig


def apply_rope(q: torch.Tensor, k: torch.Tensor, offset: int = 0, max_period: float = 10_000.0):
    """Rotary positional embedding (Su et al., 2021).

    Args:
        q, k: [B, H, T, D_head]   (D_head must be even)
        offset: position of the first timestep (useful for streaming later)
    Returns:
        rotated q, k with the same shapes.

    CHOICE, TODO(verify): interleaved pairs (x[..., 0::2], x[..., 1::2]) are rotated together.
    The paper only says "RoPE"; the half-split convention is equally valid.
    """
    D = q.shape[-1]
    T = q.shape[-2]
    assert D % 2 == 0, "D_head must be even for RoPE"
    device = q.device
    freqs = max_period ** (-torch.arange(0, D // 2, device=device, dtype=torch.float32) * 2 / D)  # [D/2]
    positions = offset + torch.arange(T, device=device, dtype=torch.float32)                    # [T]
    angles = positions[:, None] * freqs[None, :]                                               # [T, D/2]
    cos, sin = angles.cos(), angles.sin()

    def rotate(x: torch.Tensor) -> torch.Tensor:
        x_even = x[..., 0::2].float()
        x_odd = x[..., 1::2].float()
        out = torch.empty_like(x, dtype=torch.float32)
        out[..., 0::2] = x_even * cos - x_odd * sin
        out[..., 1::2] = x_even * sin + x_odd * cos
        return out.to(x.dtype)

    return rotate(q), rotate(k)


def build_local_causal_mask(T: int, context: int | None, device=None) -> torch.Tensor:
    """Boolean mask [T, T], True where attention is ALLOWED.

    allowed[t, s] = (s <= t) and (t - s < context)   (if context is None: just causal)
    """
    t = torch.arange(T, device=device)[:, None]
    s = torch.arange(T, device=device)[None, :]
    allowed = s <= t
    if context is not None:
        allowed = allowed & (t - s < context)
    return allowed


class LayerScale(nn.Module):
    """Per-channel learnable scale, initialised to a small value (CaiT, Touvron et al. 2021).
    Shapes: [..., D] -> [..., D]"""

    def __init__(self, dim: int, init: float):
        super().__init__()
        self.scale = nn.Parameter(torch.full((dim,), init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class MultiHeadSelfAttention(nn.Module):
    """Causal local MHA with RoPE.  [B, T, D] -> [B, T, D]"""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        assert cfg.d_model % cfg.num_heads == 0
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.d_model // cfg.num_heads
        self.in_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.num_heads, self.head_dim

        # 1. project and split heads: [B, T, 3D] -> 3 x [B, H, T, Dh]
        qkv = self.in_proj(x).view(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 2. rotary positions
        q, k = apply_rope(q, k, offset=offset, max_period=self.cfg.max_period)

        # 3. scaled dot-product scores, masked to the causal local window
        scores = q @ k.transpose(-1, -2) / math.sqrt(Dh)              # [B, H, T, T]
        mask = build_local_causal_mask(T, self.cfg.context if self.cfg.causal else None, device=x.device)
        if not self.cfg.causal:
            mask = torch.ones_like(mask)
        scores = scores.masked_fill(~mask, float("-inf"))

        # 4. softmax, weighted sum of values, merge heads, output projection
        attn = self.dropout(scores.softmax(dim=-1))
        out = attn @ v                                                  # [B, H, T, Dh]
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.out_proj(out)


class FeedForward(nn.Module):
    """Linear(D -> dim_ff) -> GELU -> Linear(dim_ff -> D), no bias. [B,T,D] -> [B,T,D]"""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        if cfg.activation != "gelu":
            raise ValueError(f"unsupported activation: {cfg.activation!r}")
        self.linear1 = nn.Linear(cfg.d_model, cfg.dim_feedforward, bias=False)
        self.linear2 = nn.Linear(cfg.dim_feedforward, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.gelu(self.linear1(x))))


def _make_norm(cfg: TransformerConfig) -> nn.Module:
    # CHOICE, TODO(verify): LayerNorm with eps=1e-5. Norm type is NOT IN PAPER.
    if cfg.norm == "layer_norm":
        return nn.LayerNorm(cfg.d_model, eps=1e-5)
    raise ValueError(f"unsupported norm: {cfg.norm!r}")


class TransformerLayer(nn.Module):
    """Pre-norm layer with LayerScale on both residual branches. [B,T,D] -> [B,T,D]"""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.norm1 = _make_norm(cfg)
        self.self_attn = MultiHeadSelfAttention(cfg)
        self.layer_scale_1 = LayerScale(cfg.d_model, cfg.layer_scale_init)
        self.norm2 = _make_norm(cfg)
        self.ffn = FeedForward(cfg)
        self.layer_scale_2 = LayerScale(cfg.d_model, cfg.layer_scale_init)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        x = x + self.layer_scale_1(self.self_attn(self.norm1(x), offset=offset))
        x = x + self.layer_scale_2(self.ffn(self.norm2(x)))
        return x


class Transformer(nn.Module):
    """Stack of TransformerLayer. [B,T,D] -> [B,T,D]"""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(cfg) for _ in range(cfg.num_layers)])

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, offset=offset)
        return x


class ProjectedTransformer(nn.Module):
    """Wraps a Transformer for conv-layout tensors.

    [B, input_dim, T] -> transpose -> (optional Linear input_dim->d_model)
                      -> Transformer -> (optional Linear d_model->output_dim)
                      -> transpose -> [B, output_dim, T]

    In Mimi input_dim == d_model == 512 so the projections are Identity.
    """

    def __init__(self, input_dim: int, output_dim: int, cfg: TransformerConfig):
        super().__init__()
        self.input_proj = (
            nn.Identity() if input_dim == cfg.d_model else nn.Linear(input_dim, cfg.d_model, bias=False)
        )
        self.transformer = Transformer(cfg)
        self.output_proj = (
            nn.Identity() if output_dim == cfg.d_model else nn.Linear(cfg.d_model, output_dim, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)            # [B, C, T] -> [B, T, C]
        x = self.input_proj(x)
        x = self.transformer(x)
        x = self.output_proj(x)
        return x.transpose(1, 2)         # [B, T, C] -> [B, C, T]
