"""The model interface every baseline implements (plan §4.1).

    out = model(video, audio=None, mask=None)
    out.logits     (B, K)
    out.embedding  (B, D) = F.normalize(pooled features)
    out.extras     dict (branch logits, attention maps, ...)

video: float (B, W, 88, 88), already normalised on the device, or None (audio-only).
audio: float (B, W, 104) per-frame layer-normed fbank, or None.
mask:  (B, 2) bool [video present, audio present]; AV training drops a modality per
       batch (never both), and the loss of a dropped branch is masked out.
"""
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelOutput:
    logits: torch.Tensor
    embedding: torch.Tensor
    extras: dict = field(default_factory=dict)


def present(mask, B, device, video, audio):
    if mask is None:
        mask = torch.zeros(B, 2, dtype=torch.bool, device=device)
        mask[:, 0] = video is not None
        mask[:, 1] = audio is not None
    return mask.to(device)


class LipModel(nn.Module):
    modalities = ("v",)          # input modalities this model can use

    def head_parameters(self):
        """Parameters that get train.head_lr when it is set (default: none special)."""
        return []

    def loss(self, out: ModelOutput, labels, mask, smoothing: float, branch_weight: float):
        return F.cross_entropy(out.logits.float(), labels, label_smoothing=smoothing), {}

    def frozen_modules(self):
        """Modules kept in eval mode during training (frozen BatchNorm statistics)."""
        return []

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            for m in self.frozen_modules():
                m.eval()
        return self


def l2(x):
    return F.normalize(x.float(), dim=-1)
