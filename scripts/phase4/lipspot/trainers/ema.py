"""Exponential moving average of the TRAINABLE parameters (+ float buffers), plan §4.1.

Frozen tensors (AV-HuBERT's 300M base) equal their EMA by definition, so only trainable
ones are shadowed: no second copy of a frozen encoder. Early steps use the usual
min(decay, (1+n)/(10+n)) ramp so the average is not dominated by the initialisation.
`swapped(model)` evaluates with the EMA weights and puts the live ones back.
"""
from contextlib import contextmanager

import torch


class EMA:
    def __init__(self, model, decay: float):
        self.decay = float(decay)
        self.n = 0
        self.shadow = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.detach().clone().float()
        for name, b in model.named_buffers():
            if b.dtype.is_floating_point:
                self.shadow[name] = b.detach().clone().float()

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        params = dict(model.named_parameters())
        buffers = dict(model.named_buffers())
        for name, s in self.shadow.items():
            live = params.get(name, buffers.get(name))
            if name in buffers:
                s.copy_(live.float())          # BN statistics: follow, do not average
            else:
                s.mul_(d).add_(live.detach().float(), alpha=1 - d)

    @contextmanager
    def swapped(self, model):
        live = {}
        tensors = dict(model.named_parameters())
        tensors.update(dict(model.named_buffers()))
        with torch.no_grad():
            for name, s in self.shadow.items():
                t = tensors[name]
                live[name] = t.detach().clone()
                t.copy_(s.to(t.dtype))
        try:
            yield model
        finally:
            with torch.no_grad():
                for name, v in live.items():
                    tensors[name].copy_(v)

    def state_dict(self):
        return {"decay": self.decay, "n": self.n,
                "shadow": {k: v.cpu() for k, v in self.shadow.items()}}

    def load_state_dict(self, d, device=None):
        self.decay, self.n = d["decay"], d["n"]
        for k, v in d["shadow"].items():
            if k in self.shadow:
                self.shadow[k] = v.to(device or self.shadow[k].device).float()

    def to(self, device):
        self.shadow = {k: v.to(device) for k, v in self.shadow.items()}
        return self
