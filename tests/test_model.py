import torch

from mimi.config import MimiConfig, QuantizerConfig, SEANetConfig, TransformerConfig
from mimi.model import MimiModel


def small_cfg() -> MimiConfig:
    return MimiConfig(
        seanet=SEANetConfig(n_filters=8),
        transformer=TransformerConfig(num_layers=2, dim_feedforward=256),
        quantizer=QuantizerConfig(bins=64),
    )


def test_config_derived():
    cfg = MimiConfig()
    assert cfg.encoder_frame_rate == 25.0
    assert cfg.downsample_stride == 2
    assert abs(cfg.bitrate_kbps - 1.1) < 1e-6


def test_encode_decode_shapes():
    model = MimiModel(small_cfg()).eval()
    wav = torch.randn(2, 1, 1920 * 5)
    codes = model.encode(wav)
    assert codes.shape == (2, 8, 5) and codes.dtype == torch.long
    assert model.decode(codes).shape == wav.shape


def test_forward_train_handles_unaligned_length():
    model = MimiModel(small_cfg()).train()
    wav = torch.randn(2, 1, 1920 * 4 + 123)
    out = model(wav)
    assert out.wav_hat.shape == wav.shape
    assert out.semantic_latent.shape[-1] == 5
    out.wav_hat.abs().mean().backward()
