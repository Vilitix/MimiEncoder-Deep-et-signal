import torch

from mimi.config import SEANetConfig
from mimi.modules.seanet import SEANetDecoder, SEANetEncoder, SEANetResnetBlock
from tests.conftest import assert_causal


def test_hop_length():
    assert SEANetConfig().hop_length == 960


def test_resblock_shape():
    blk = SEANetResnetBlock(16, dilations=(2, 1))
    x = torch.randn(2, 16, 100)
    assert blk(x).shape == x.shape


def test_encoder_decoder_shapes():
    cfg = SEANetConfig(n_filters=8)  # small for speed
    enc, dec = SEANetEncoder(cfg), SEANetDecoder(cfg)
    x = torch.randn(2, 1, 960 * 10)
    z = enc(x)
    assert z.shape == (2, cfg.dimension, 10)
    assert dec(z).shape == x.shape


def test_encoder_is_causal():
    cfg = SEANetConfig(n_filters=8)
    enc = SEANetEncoder(cfg).eval()
    x = torch.randn(1, 1, 960 * 10)
    assert_causal(enc, x, t_in=960 * 5, t_out=5, atol=1e-4)
