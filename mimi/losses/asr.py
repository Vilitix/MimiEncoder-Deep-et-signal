"""English CTC supervision on the reconstructed waveform."""

import torch
import torch.nn.functional as F
from torch import nn


def greedy_targets(ids: torch.Tensor, blank: int):
    """Collapse adjacent duplicates before dropping blanks, preserving A-blank-A."""
    keep = ids != blank
    keep[:, 1:] &= ids[:, 1:] != ids[:, :-1]
    return ids[keep], keep.sum(dim=1)


class RecognitionLoss(nn.Module):
    """Match the clean crop's greedy transcript, allowing flexible timing via CTC."""

    def __init__(self, recognizer: nn.Module, sample_rate: int):
        super().__init__()
        from torchaudio.transforms import Resample

        self.recognizer = recognizer.eval().requires_grad_(False)
        self.blank = recognizer.config.pad_token_id
        self.resample = Resample(sample_rate, 16000)

    @classmethod
    def from_local(cls, path, sample_rate):
        from transformers import Wav2Vec2ForCTC

        model = Wav2Vec2ForCTC.from_pretrained(path, local_files_only=True, use_safetensors=True)
        return cls(model, sample_rate)

    def train(self, mode=True):
        return super().train(False)

    def logits(self, wav):
        x = self.resample(wav).squeeze(1)
        var, mean = torch.var_mean(x, dim=-1, correction=0, keepdim=True)
        return self.recognizer((x - mean) * torch.rsqrt(var + 1e-7)).logits

    def forward(self, wav, reconstructed):
        with torch.no_grad():
            targets, lengths = greedy_targets(self.logits(wav).argmax(-1), self.blank)
        # Keep autograd through the frozen model on the decoded side.
        logits = self.logits(reconstructed)
        batch, frames, _ = logits.shape
        loss = F.ctc_loss(
            logits.float().log_softmax(-1).transpose(0, 1).contiguous(),
            targets, torch.full((batch,), frames, dtype=torch.long), lengths.cpu(),
            blank=self.blank, reduction="none",
        )
        # Each non-empty crop contributes its mean cost per target character.
        valid = lengths > 0
        return ((loss / lengths.clamp_min(1)) * valid).sum() / valid.sum().clamp_min(1)
