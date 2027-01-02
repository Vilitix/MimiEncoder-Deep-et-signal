"""All hyperparameters of Mimi in one place.
"""

import math
from dataclasses import dataclass, field


@dataclass
class SEANetConfig:
    channels: int = 1                 # mono audio
    dimension: int = 512              # latent dim D at the encoder output
    n_filters: int = 64               # channels of the first conv; doubled at each downsampling
    ratios: tuple[int, ...] = (8, 6, 5, 4)  # DECODER order; encoder uses reversed(ratios) = 4,5,6,8
    kernel_size: int = 7              # first conv
    last_kernel_size: int = 3         # last conv
    residual_kernel_size: int = 3
    n_residual_layers: int = 1        # residual blocks per stage
    dilation_base: int = 2
    compress: int = 2                 # hidden = dim // compress inside residual blocks
    causal: bool = True
    pad_mode: str = "constant"        # TODO(verify)
    true_skip: bool = True            # identity skip connection in residual blocks
    activation: str = "ELU"

    @property
    def hop_length(self) -> int:
        """Total downsampling factor of the conv encoder"""
        res = 1
        for x in self.ratios:
            res*=x
        return res


@dataclass
class TransformerConfig:
    d_model: int = 512
    num_heads: int = 8
    num_layers: int = 8
    dim_feedforward: int = 2048
    causal: bool = True
    context: int = 250                # local attention window, in 25 Hz frames (= 10 s)
                                      # TODO(verify): paper §3.3.1 says both "250 frames (20 seconds)"
                                      # and "10s (250 frames before the last downsampling)". 25 Hz -> 10 s.
    max_period: float = 10_000.0      # RoPE base
    layer_scale_init: float = 0.01    # LayerScale initial value
    norm: str = "layer_norm"
    activation: str = "gelu"
    dropout: float = 0.0


@dataclass
class QuantizerConfig:
    dimension: int = 256              # codebook vector dim (input 512 is projected to 256)
    input_dimension: int = 512
    n_q: int = 8                      # total number of codebooks Q (1 semantic + 7 acoustic)
    n_q_semantic: int = 1
    bins: int = 2048                  # codebook size (11 bits per code)
    decay: float = 0.99               # EMA decay for codebook updates
    epsilon: float = 1e-5             # Laplace smoothing
    threshold_usage_ratio: float = 0.1  # TODO(verify) dead-code replacement threshold
    kmeans_init: bool = True
    kmeans_iters: int = 10            # TODO(verify)
    quantizer_dropout: bool = True    # sample n_q in [1, Q] during training (bitrate scalability)


@dataclass
class DiscriminatorConfig:
    filters: int = 32
    n_ffts: tuple[int, ...] = (2048, 1024, 512, 256, 128)
    hop_lengths: tuple[int, ...] = (512, 256, 128, 64, 32)
    win_lengths: tuple[int, ...] = (2048, 1024, 512, 256, 128)
    in_channels: int = 1
    dilations: tuple[int, ...] = (1, 2, 4)
    kernel_size: tuple[int, int] = (3, 9)
    stride: tuple[int, int] = (1, 2)
    leaky_relu_slope: float = 0.2


@dataclass
class LossConfig:
    # The paper trains with adversarial + feature-matching only. Find the weights.
    adv_weight: float = 1.0           # TODO(verify)
    feat_weight: float = 3.0          # TODO(verify)  (EnCodec used 3; check what Mimi uses)
    distill_weight: float = 1.0       # TODO(verify)  weight of the WavLM cosine distillation
    commit_weight: float = 1.0        # TODO(verify)  VQ commitment loss
    use_reconstruction_losses: bool = False  # ablation in the paper: L1/mel recon losses
    asr_weight: float = 0.0          # optional English CTC on reconstructed audio


@dataclass
class TrainConfig:
    batch_size: int = 128
    segment_seconds: float = 12.0
    num_steps: int = 4_000_000
    lr: float = 8e-4
    betas: tuple[float, float] = (0.5, 0.9)
    weight_decay: float = 5e-2        # applied to the Transformer params only
    ema_decay: float = 0.99           # EMA of model weights (for eval)
    quantization_rate: float = 0.5    # apply quantization to 50% of the sequences
    disc_lr: float = 8e-4             # TODO(verify)
    accum_steps: int = 1
    warmup_steps: int = 0
    warmup_after: int = 0  # completed updates before a new warmup on resume
    decay_steps: int = 0
    schedule_steps: int | None = None  # fixed horizon, independent of stopping/resuming
    warmup_start_factor: float = 0.01
    min_lr_factor: float = 0.1

    def validate_schedule(self):
        if not all(math.isfinite(lr) and lr > 0 for lr in (self.lr, self.disc_lr)):
            raise ValueError("Generator and discriminator peak rates must be finite and positive")
        if not (0 <= self.warmup_start_factor <= 1 and 0 <= self.min_lr_factor <= 1):
            raise ValueError("Learning rate factors must be in [0, 1]")
        if self.num_steps < 1 or self.warmup_after < 0 or self.warmup_steps < 0 or self.decay_steps < 0:
            raise ValueError("Steps must be positive and phase lengths nonnegative")
        if self.decay_steps and self.schedule_steps is None:
            self.schedule_steps = self.num_steps  # persist the original end step in the checkpoint
        if self.schedule_steps is not None:
            if self.schedule_steps < self.warmup_after + max(1, self.warmup_steps) + self.decay_steps:
                raise ValueError("Schedule needs room for at least one peak update before decay")

    def lr_factor(self, update: int) -> float:
        """Multiplier for a one-based optimizer update. A one-step warmup reaches peak immediately."""
        local_step = update - self.warmup_after
        if 0 < local_step < self.warmup_steps:
            progress = (local_step - 1) / (self.warmup_steps - 1)
            return self.warmup_start_factor + (1 - self.warmup_start_factor) * progress
        if self.decay_steps:
            end = self.schedule_steps if self.schedule_steps is not None else self.num_steps
            start = end - self.decay_steps
            if update > start:
                progress = min(1.0, (update - start) / self.decay_steps)
                cosine = 0.5 * (1 + math.cos(math.pi * progress))
                return self.min_lr_factor + (1 - self.min_lr_factor) * cosine
        return 1.0


@dataclass
class MimiConfig:
    sample_rate: int = 24_000
    frame_rate: float = 12.5
    seanet: SEANetConfig = field(default_factory=SEANetConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    quantizer: QuantizerConfig = field(default_factory=QuantizerConfig)
    discriminator: DiscriminatorConfig = field(default_factory=DiscriminatorConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def encoder_frame_rate(self) -> float:
        """Frame rate at the SEANet output."""
        return self.sample_rate / self.seanet.hop_length

    @property
    def downsample_stride(self) -> int:
        """Stride of the learnt resampling conv"""
        return round(self.encoder_frame_rate / self.frame_rate)

    @property
    def bitrate_kbps(self) -> float:
        """Bitrate in kbps for n_q codebooks. Paper: 1.1 kbps for Q=8."""
        return self.frame_rate * self.quantizer.n_q * math.log2(self.quantizer.bins) / 1000
