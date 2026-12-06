"""Model 5, upper bound: AV-HuBERT (Large) frozen + in-tree LoRA (plan §4.2, D6, D11).

  base      lipspot.models.avhubert.encoder, weights from tools/convert_avhubert.py
            (models/avhubert/<name>.pt, strict load), every base tensor frozen; the ResNet
            front-end's BatchNorms stay in eval mode (frozen running statistics)
  LoRA      r=16, alpha=32, dropout 0.05 on q_proj, v_proj, out_proj, fc1, fc2 of every
            transformer layer: W x + (alpha / r) B A dropout(x), A Kaiming, B zeros
  trainable LoRA A/B, the head, LayerNorms if `unfreeze_layer_norms`, the ResNet's last
            stage if `unfreeze_frontend_last_stage` (our 88x88 crops are not the 96->88
            centre crops it was pretrained on)
  head      mean over time -> dropout -> Linear(D, K); embedding = L2(mean), D = 1024
Modalities av | v | a: a missing modality's features are zeros (AV-HuBERT's own rule).
Checkpoints keep only trainable tensors (+ the unfrozen BN statistics) and the base
checkpoint's sha256 (tens of MB instead of 1.2 GB).
"""
import json
import math
from pathlib import Path

import torch
import torch.nn as nn

from ... import paths
from ..base import LipModel, ModelOutput, l2
from .encoder import AVHubertEncoder


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling


def apply_lora(module: nn.Module, targets, r, alpha, dropout) -> int:
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(child, r, alpha, dropout))
            n += 1
        else:
            n += apply_lora(child, targets, r, alpha, dropout)
    return n


def load_converted(path):
    """-> (state_dict, meta) written by tools/convert_avhubert.py."""
    path = Path(path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return ck, meta


class AVHubertLoRA(LipModel):
    modalities = ("v", "a")
    save_trainable_only = True

    def __init__(self, cfg: dict, n_classes: int):
        super().__init__()
        m = cfg["model"]
        arch = {k: m[k] for k in ("layers", "dim", "ffn", "heads", "pos_conv", "pos_conv_groups",
                                  "audio_dim", "stem_channels", "widths", "blocks") if k in m}
        self.base_sha256 = "random-init"
        sd = None
        ckpt = m.get("checkpoint", "")
        if ckpt:
            p = paths.resolve(ckpt) if not Path(ckpt).is_absolute() else Path(ckpt)
            if not p.exists():
                raise SystemExit(
                    f"AV-HuBERT weights {p.as_posix()} missing: download the official Large "
                    f"checkpoint and run tools/convert_avhubert.py (scripts/phase4/README.md, G4)")
            sd, meta = load_converted(p)
            arch = dict(meta["arch"])
            self.base_sha256 = meta["source_sha256"]
        elif not m.get("allow_random_init"):
            raise SystemExit("avhubert_lora: model.checkpoint is empty (random init is for the "
                             "smoke test only: model.allow_random_init)")
        self.arch = arch
        # A random base (smoke test) must be the SAME tensor at training and at evaluation:
        # checkpoints hold only the trainable part, so the frozen base is rebuilt from a
        # fixed seed instead of the global RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.encoder = AVHubertEncoder(arch, dropout=m.get("dropout", 0.1))
        if sd is not None:
            self.encoder.load_state_dict(sd, strict=True)     # silent mapping errors fail here
        for p_ in self.encoder.parameters():
            p_.requires_grad_(False)
        self.n_lora = apply_lora(self.encoder.encoder, set(m["lora_targets"]), m["lora_r"],
                                 m["lora_alpha"], m["lora_dropout"])
        if m.get("unfreeze_layer_norms", True):
            for mod in self.encoder.modules():
                if isinstance(mod, nn.LayerNorm):
                    for p_ in mod.parameters():
                        p_.requires_grad_(True)
        self.trunk_last = None
        if m.get("unfreeze_frontend_last_stage", False):
            trunk = self.encoder.feature_extractor_video.resnet.trunk
            self.trunk_last = getattr(trunk, f"layer{trunk.n_layers}")
            for p_ in self.trunk_last.parameters():
                p_.requires_grad_(True)
        D = self.encoder.dim
        self.drop = nn.Dropout(m.get("dropout", 0.1))
        self.fc = nn.Linear(D, n_classes)
        self.dim = D

    def head_parameters(self):
        return list(self.fc.parameters())

    def frozen_modules(self):
        res = self.encoder.feature_extractor_video.resnet
        mods = [res.frontend3D] + [getattr(res.trunk, f"layer{i + 1}")
                                   for i in range(res.trunk.n_layers)]
        return [mm for mm in mods if mm is not self.trunk_last]

    def extra_saved_keys(self):
        """BN running statistics of an unfrozen front-end stage."""
        if self.trunk_last is None:
            return set()
        names = {id(b): n for n, b in self.named_buffers()}
        return {names[id(b)] for b in self.trunk_last.buffers() if id(b) in names}

    def forward(self, video, audio=None, mask=None, need_attn=False):
        v = video.unsqueeze(1) if video is not None else None       # (B,1,T,H,W)
        a = audio.transpose(1, 2) if audio is not None else None    # (B,F,T)
        x = self.encoder.extract(v, a, mask)
        pooled = x.mean(1)
        return ModelOutput(self.fc(self.drop(pooled)), l2(pooled))
