import pytest
import torch


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def assert_causal(fn, x: torch.Tensor, t_in: int, t_out: int, atol: float = 1e-5):
    """Perturbing the input at time >= t_in must not change outputs at time < t_out.
    x: [B, C, T]. fn maps [B, C, T] -> [B, C', T']."""
    y1 = fn(x)
    x2 = x.clone()
    x2[..., t_in:] = torch.randn_like(x2[..., t_in:])
    y2 = fn(x2)
    assert torch.allclose(y1[..., :t_out], y2[..., :t_out], atol=atol), "output depends on the future!"
