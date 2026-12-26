import torch

from mimi.config import TransformerConfig
from mimi.modules.transformer import ProjectedTransformer, apply_rope, build_local_causal_mask
from tests.conftest import assert_causal

SMALL = TransformerConfig(d_model=64, num_heads=4, num_layers=2, dim_feedforward=128, context=8)


def test_mask():
    m = build_local_causal_mask(5, context=2)
    expected = torch.tensor([
        [1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 0, 1, 1, 0],
        [0, 0, 0, 1, 1],
    ], dtype=torch.bool)
    assert torch.equal(m.cpu(), expected)


def test_rope_preserves_norm_and_is_relative():
    q = torch.randn(1, 2, 10, 16)
    k = torch.randn(1, 2, 10, 16)
    qr, kr = apply_rope(q, k)
    assert torch.allclose(qr.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    # Relative property: <R(m)q, R(n)k> depends only on m - n -> shifting both by an offset changes nothing.
    qs, ks = apply_rope(q, k, offset=7)
    assert torch.allclose(qr @ kr.transpose(-1, -2), qs @ ks.transpose(-1, -2), atol=1e-4)


def test_projected_transformer_shape():
    tr = ProjectedTransformer(64, 64, SMALL)
    x = torch.randn(2, 64, 20)
    assert tr(x).shape == x.shape


def test_transformer_is_causal():
    tr = ProjectedTransformer(64, 64, SMALL).eval()
    assert_causal(tr, torch.randn(1, 64, 20), t_in=12, t_out=12)


def test_local_context():
    """With context=8, each layer at t sees [t-7, t]. After 2 layers the receptive field is
    [t-14, t], so the output at t=19 only depends on inputs 5..19."""
    tr = ProjectedTransformer(64, 64, SMALL).eval()
    x = torch.randn(1, 64, 20)
    y1 = tr(x)
    x2 = x.clone()
    x2[..., :5] = torch.randn_like(x2[..., :5])  # inputs 0..4 are outside the receptive field of t=19
    y2 = tr(x2)
    assert torch.allclose(y1[..., 19], y2[..., 19], atol=1e-5)
