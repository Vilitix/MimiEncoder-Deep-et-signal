import torch

from mimi.config import QuantizerConfig
from mimi.quantization.codebook import EuclideanCodebook, VectorQuantization, kmeans
from mimi.quantization.rvq import ResidualVectorQuantization, SplitResidualVectorQuantizer


def test_kmeans_finds_clusters():
    centers = torch.tensor([[-5.0, -5.0], [5.0, 5.0], [5.0, -5.0]])
    x = torch.cat([c + 0.1 * torch.randn(200, 2) for c in centers])
    means, counts = kmeans(x, 3, num_iters=20)
    assert means.shape == (3, 2) and counts.sum() == 600
    d = torch.cdist(centers, means).min(dim=1).values
    assert (d < 0.5).all()


def test_codebook_encode_is_nearest_neighbour():
    cb = EuclideanCodebook(dim=4, codebook_size=16, kmeans_init=False)
    x = torch.randn(10, 4)
    codes = cb.encode(x)
    brute = torch.cdist(x, cb.embedding).argmin(dim=-1)
    assert torch.equal(codes, brute)


def test_codebook_ema_moves_toward_data():
    cb = EuclideanCodebook(dim=2, codebook_size=4, kmeans_init=True, decay=0.9).train()
    x = torch.randn(512, 2) + 10.0
    for _ in range(20):
        cb(x)
    assert (cb.embedding.mean(0) - 10).abs().max() < 2.0


def test_vq_straight_through_gradient():
    vq = VectorQuantization(dim=32, codebook_size=64, codebook_dim=8).train()
    x = torch.randn(2, 32, 10, requires_grad=True)
    q, codes, loss = vq(x)
    assert q.shape == x.shape and codes.shape == (2, 10)
    (q.sum() + loss).backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_rvq_error_decreases_with_levels():
    rvq = ResidualVectorQuantization(num_quantizers=6, dim=16, codebook_size=32).train()
    x = torch.randn(4, 16, 64)
    for _ in range(10):
        rvq(x)  # let k-means / EMA settle
    rvq.eval()
    errs = [(rvq(x, n_q=n)[0] - x).pow(2).mean().item() for n in (1, 3, 6)]
    assert errs[0] > errs[1] > errs[2]


def test_split_rvq_shapes():
    cfg = QuantizerConfig(bins=64, n_q=8)
    q = SplitResidualVectorQuantizer(cfg).eval()
    x = torch.randn(2, 512, 12)
    res, semantic = q(x, frame_rate=12.5)
    assert res.x.shape == x.shape
    assert res.codes.shape == (2, 8, 12)
    assert semantic.shape == x.shape
    assert torch.allclose(q.decode(res.codes), res.x, atol=1e-5)
