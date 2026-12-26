"""Step 5 — A single vector quantizer.

Concepts to implement (from VQ-VAE / SoundStream / EnCodec, reused by Mimi):

1. Nearest-neighbour lookup:  code = argmin_k ||x - e_k||^2
   Expand ||x||^2 - 2 x.e_k + ||e_k||^2 to do it with one matmul.

2. Straight-through estimator:  q_st = x + (q - x).detach()
   Forward value is q, gradient flows to x as if quantization were identity.

3. Codebook learning with EMA (no gradient into the codebook):
       cluster_size  <- decay * cluster_size + (1-decay) * counts_k
       embedding_sum <- decay * embedding_sum + (1-decay) * sum_{x assigned to k} x
       e_k = embedding_sum / (laplace_smoothed cluster_size)

4. Commitment loss:  || x - sg(q) ||^2  (pushes the encoder toward its codes).

5. k-means init: on the first training batch, run k-means on the inputs and
   use the centroids as initial codebook.

6. Dead code replacement: codes whose EMA usage falls below a threshold are
   re-initialised with random vectors from the current batch.

In multi-GPU training, steps 3, 5 and 6 need all_reduce / broadcast — leave a
TODO for it, single-GPU first.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def _sq_distances(x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """Squared L2 distances between rows of x [N, D] and rows of e [K, D] -> [N, K].
    ||x - e||^2 = ||x||^2 - 2 x.e + ||e||^2, computed with one matmul."""
    return x.pow(2).sum(-1, keepdim=True) - 2 * x @ e.t() + e.pow(2).sum(-1)[None, :]


def kmeans(samples: torch.Tensor, num_clusters: int, num_iters: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain k-means (Lloyd).

    Args:
        samples: [N, D]
    Returns:
        means:  [num_clusters, D]
        counts: [num_clusters]   number of samples per cluster at the last iteration

    Init means with random samples (with replacement if N < num_clusters);
    keep old mean for empty clusters.
    """
    N, D = samples.shape
    device = samples.device
    if N >= num_clusters:
        idx = torch.randperm(N, device=device)[:num_clusters]
    else:
        idx = torch.randint(0, N, (num_clusters,), device=device)
    means = samples[idx].clone()
    counts = torch.zeros(num_clusters, device=device, dtype=samples.dtype)

    for _ in range(num_iters):
        assign = _sq_distances(samples, means).argmin(dim=-1)                 # [N]
        counts = torch.bincount(assign, minlength=num_clusters).to(samples.dtype)  # [K]
        sums = torch.zeros_like(means).index_add_(0, assign, samples)         # [K, D]
        nonempty = counts > 0
        means[nonempty] = sums[nonempty] / counts[nonempty, None]             # empty clusters keep old mean
    return means, counts


class EuclideanCodebook(nn.Module):
    """Codebook with EMA updates, k-means init and dead-code replacement.

    Buffers (not parameters! there is no gradient into the codebook):
        initialized:   bool scalar
        cluster_usage: [K]       EMA of the number of vectors assigned to each code
        embedding_sum: [K, D]    EMA of the sum of vectors assigned to each code

    The embedding itself is derived: embedding = embedding_sum / cluster_usage (smoothed).

    TODO (multi-GPU): counts/sums of the EMA update, the k-means init and the dead-code
    replacement must be all_reduce'd / broadcast across ranks. Single-GPU only here.
    """

    def __init__(
        self,
        dim: int,
        codebook_size: int,
        decay: float = 0.99,
        epsilon: float = 1e-5,
        threshold_usage_ratio: float = 0.1,
        kmeans_init: bool = True,
        kmeans_iters: int = 10,
    ):
        super().__init__()
        self.dim = dim
        self.codebook_size = codebook_size
        self.decay = decay
        self.epsilon = epsilon
        self.threshold_usage_ratio = threshold_usage_ratio
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        # Without k-means init, the random codebook below is the final init.
        self.register_buffer("initialized", torch.tensor(not kmeans_init))
        self.register_buffer("cluster_usage", torch.ones(codebook_size))
        self.register_buffer("embedding_sum", torch.randn(codebook_size, dim))

    @property
    def embedding(self) -> torch.Tensor:
        """[K, D]"""
        # CHOICE, TODO(verify): clamp(min=epsilon) as in the skeleton's hint, rather than the
        # Laplace smoothing (n_k + eps) / (n + K*eps) * n described in the module docstring.
        return self.embedding_sum / self.cluster_usage.clamp(min=self.epsilon)[:, None]

    @torch.no_grad()
    def _init_with_kmeans(self, x: torch.Tensor) -> None:
        """x: [N, D]. Run kmeans, fill embedding_sum and cluster_usage, set initialized."""
        means, counts = kmeans(x, self.codebook_size, self.kmeans_iters)
        counts = counts.clamp(min=1.0)  # avoid zero usage for empty clusters
        self.embedding_sum.copy_(means * counts[:, None])
        self.cluster_usage.copy_(counts)
        self.initialized.fill_(True)

    @torch.no_grad()
    def _replace_dead_codes(self, x: torch.Tensor) -> None:
        """x: [N, D]. Codes with cluster_usage < threshold_usage_ratio * (N / K) get
        replaced by random vectors from x (set embedding_sum = x_rand, cluster_usage = 1)."""
        N = x.shape[0]
        threshold = self.threshold_usage_ratio * N / self.codebook_size
        dead = self.cluster_usage < threshold
        n_dead = int(dead.sum())
        if n_dead == 0:
            return
        idx = torch.randint(0, N, (n_dead,), device=x.device)
        self.embedding_sum[dead] = x[idx].to(self.embedding_sum.dtype)
        self.cluster_usage[dead] = 1.0

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., D] -> codes [...] (long). Nearest neighbour in L2."""
        shape = x.shape[:-1]
        flat = x.reshape(-1, self.dim).to(self.embedding_sum.dtype)
        codes = _sq_distances(flat, self.embedding).argmin(dim=-1)
        return codes.view(shape)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """codes [...] -> [..., D]"""
        return F.embedding(codes, self.embedding)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [..., D]
        Returns:
            quantized: [..., D]  (NOT straight-through here; done by the caller)
            codes:     [...]
        In training mode: k-means init if needed, EMA update, dead code replacement.
        """
        flat = x.detach().reshape(-1, self.dim).to(self.embedding_sum.dtype)

        if self.training and not bool(self.initialized):
            self._init_with_kmeans(flat)

        codes = self.encode(x)
        quantized = self.decode(codes).to(x.dtype)

        if self.training:
            with torch.no_grad():
                flat_codes = codes.reshape(-1)
                counts = torch.bincount(flat_codes, minlength=self.codebook_size).to(flat.dtype)
                sums = torch.zeros_like(self.embedding_sum).index_add_(0, flat_codes, flat)
                self.cluster_usage.mul_(self.decay).add_(counts, alpha=1 - self.decay)
                self.embedding_sum.mul_(self.decay).add_(sums, alpha=1 - self.decay)
                self._replace_dead_codes(flat)

        return quantized, codes


@dataclass
class QuantizedResult:
    x: torch.Tensor                       # quantized latents, [B, D, T]
    codes: torch.Tensor                   # [B, n_q, T]  (long)
    bandwidth: torch.Tensor | None = None  # kbps, for logging
    penalty: torch.Tensor | None = None   # commitment loss
    metrics: dict | None = None


class VectorQuantization(nn.Module):
    """One VQ layer with optional input/output projections.

    Input in conv layout [B, D_in, T]. Internally:
        project D_in -> codebook_dim (if different), quantize, project back.

    Returns (quantized_st [B, D_in, T], codes [B, T], commit_loss scalar)
    """

    def __init__(self, dim: int, codebook_size: int, codebook_dim: int | None = None, **codebook_kwargs):
        super().__init__()
        codebook_dim = dim if codebook_dim is None else codebook_dim
        self.dim = dim
        self.codebook_dim = codebook_dim
        if codebook_dim == dim:
            self.project_in = nn.Identity()
            self.project_out = nn.Identity()
        else:
            self.project_in = nn.Linear(dim, codebook_dim)
            self.project_out = nn.Linear(codebook_dim, dim)
        self.codebook = EuclideanCodebook(dim=codebook_dim, codebook_size=codebook_size, **codebook_kwargs)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """[B, D, T] -> [B, T]"""
        x = self.project_in(x.transpose(1, 2))
        return self.codebook.encode(x)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """[B, T] -> [B, D, T]"""
        q = self.codebook.decode(codes)
        return self.project_out(q).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.project_in(x.transpose(1, 2))           # [B, T, codebook_dim]
        quantized, codes = self.codebook(x)
        if self.training:
            commit_loss = F.mse_loss(x, quantized.detach())
        else:
            commit_loss = torch.zeros((), device=x.device, dtype=x.dtype)
        quantized = x + (quantized - x).detach()         # straight-through
        quantized = self.project_out(quantized).transpose(1, 2)  # [B, D_in, T]
        return quantized, codes, commit_loss
