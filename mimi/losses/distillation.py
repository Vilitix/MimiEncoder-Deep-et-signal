"""Step 10 — Semantic distillation from WavLM (§3.3).

A frozen, non-causal self-supervised model (WavLM) produces "semantic"
embeddings at 50 Hz from 16 kHz audio. Mimi distills them into the output of
the FIRST (semantic) quantizer:

    target  = WavLM(resample(wav, 24k -> 16k))            [B, T_50Hz, D_wavlm]
    target  = downsample 50 Hz -> 12.5 Hz                 [B, T_12.5, D_wavlm]
    student = Linear(512 -> D_wavlm)(semantic_latent)     [B, T_12.5, D_wavlm]
    L_distill = mean_t ( 1 - cos(student_t, target_t) )

Points to find in the paper:
  - which WavLM checkpoint / which layer's output is the target? TODO(verify)
    Paper §3.3.2 (footnote 8): microsoft/wavlm-large. The layer is NOT IN PAPER.
  - how exactly is the 50 Hz -> 12.5 Hz downsampling done (pooling? strided conv?) TODO(verify)
    Paper §3.3.2: average pooling, kernel 8, stride 4, NON-causal ("critical for performance").
  - the teacher is non-causal but the student is causal: what does that imply?
"""

import torch
import torch.nn.functional as F
from torch import nn


class WavLMTeacher(nn.Module):
    """Frozen WavLM wrapper.  wav [B,1,T]@24kHz -> embeddings [B, T_12.5Hz, D_wavlm].

    Kept in eval mode with no grad. Exclude it from the optimizer and from the model
    checkpoint: it is a fixed target that from_pretrained can always reload.
    """

    def __init__(self, model_name: str = "microsoft/wavlm-large", layer: int | None = None,
                 input_sample_rate: int = 24_000, target_frame_rate: float = 12.5):
        super().__init__()
        # Imported here so that importing this module (e.g. for the loss) stays light.
        import torchaudio
        from transformers import WavLMModel

        self.model = WavLMModel.from_pretrained(model_name)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

        # CHOICE, TODO(verify): layer=None -> last layer. The layer is NOT IN PAPER.
        self.layer = layer
        self.resample = torchaudio.transforms.Resample(input_sample_rate, 16_000)
        self.target_frame_rate = target_frame_rate

        teacher_rate = 50.0  # WavLM frame rate (20 ms per frame at 16 kHz)
        self.pool_stride = round(teacher_rate / target_frame_rate)  # 4
        self.pool_kernel = 2 * self.pool_stride                     # 8, as in the paper

    def train(self, mode: bool = True):
        # Stay in eval (dropout off) even when a parent module calls .train().
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = self.resample(wav).squeeze(1)                       # [B, T16k]
        # TODO(verify): check `do_normalize` in the checkpoint's preprocessor_config.json;
        # if true, normalise x to zero mean / unit variance per clip here.
        if self.layer is None:
            h = self.model(x).last_hidden_state                 # [B, T50, 1024]
        else:
            out = self.model(x, output_hidden_states=True)
            h = out.hidden_states[self.layer]                   # [B, T50, 1024]

        # 50 Hz -> 12.5 Hz: average pooling, kernel 8, stride 4, NON-causal (paper §3.3.2).
        # CHOICE, TODO(verify): centred window via symmetric padding of (kernel - stride) / 2.
        h = h.transpose(1, 2)                                   # [B, 1024, T50]  (pooling acts on the last axis)
        h = F.avg_pool1d(
            h,
            kernel_size=self.pool_kernel,
            stride=self.pool_stride,
            padding=(self.pool_kernel - self.pool_stride) // 2,
            count_include_pad=False,
        )
        return h.transpose(1, 2)                                # [B, T12.5, 1024]


class DistillationHead(nn.Module):
    """Trainable projection from Mimi's semantic latent to the teacher space.
    [B, 512, T] -> [B, T, D_wavlm]

    Paper §3.3.2: "a linear projection with an output dimension of 1024".
    CHOICE, TODO(verify): with a bias (NOT IN PAPER).
    """

    def __init__(self, in_dim: int = 512, teacher_dim: int = 1024):
        super().__init__()
        self.proj = nn.Linear(in_dim, teacher_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.transpose(1, 2))                     # [B, 512, T] -> [B, T, 1024]


def cosine_distillation_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """student, teacher: [B, T, D]. Crop both to the shortest T first.
    Returns mean(1 - cosine_similarity) over B and T (cosine taken per frame, along D)."""
    T = min(student.shape[1], teacher.shape[1])
    student = student[:, :T]
    teacher = teacher[:, :T].detach()                           # the teacher is a fixed target
    cos = F.cosine_similarity(student, teacher, dim=-1)         # [B, T]
    return (1 - cos).mean()
