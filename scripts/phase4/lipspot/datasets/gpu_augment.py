"""Batch augmentation and normalisation on the training device (plan §4.1).

The loader ships uint8 (B,W,88,88); per sample, on the device:
  reflect-pad 4 + random 88x88 crop, horizontal flip p=0.5, brightness / contrast
  +-20 %, up to 2 time masks of <= 5 frames (filled with the sample mean),
then (x/255 - mean) / std. Every random number is drawn from the CPU torch.Generator of
the optimiser step (seed, epoch, step) and moved to the device, so the augmentation is
the same on CPU and GPU and after a resume, and duplicate rows in one epoch (draws are
with replacement) still get different augmentation. Eval: normalisation only.

Audio (AV models): per-frame layer norm over the 104 fbank dims, AV-HuBERT's recipe.
"""
import torch
import torch.nn.functional as F


class GpuAugment:
    def __init__(self, aug: dict, mean: float, std: float):
        self.pad = int(aug.get("pad", 4))
        self.flip_p = float(aug.get("flip_p", 0.5))
        self.brightness = float(aug.get("brightness", 0.2))
        self.contrast = float(aug.get("contrast", 0.2))
        self.time_masks = int(aug.get("time_masks", 2))
        self.time_mask_max = int(aug.get("time_mask_max", 5))
        self.mean, self.std = float(mean), float(std)

    def normalize(self, x):
        return (x - self.mean) / self.std

    def eval(self, video_u8):
        return self.normalize(video_u8.float() / 255.0)

    def draws(self, B: int, W: int, gen: torch.Generator) -> dict:
        p = self.pad
        d = {"oy": torch.randint(0, 2 * p + 1, (B,), generator=gen),
             "ox": torch.randint(0, 2 * p + 1, (B,), generator=gen),
             "flip": torch.rand(B, generator=gen) < self.flip_p,
             "bright": 1 + (torch.rand(B, generator=gen) * 2 - 1) * self.brightness,
             "contr": 1 + (torch.rand(B, generator=gen) * 2 - 1) * self.contrast}
        mask = torch.zeros(B, W, dtype=torch.bool)
        t = torch.arange(W)
        for _ in range(self.time_masks):
            length = torch.randint(0, self.time_mask_max + 1, (B,), generator=gen)
            start = (torch.rand(B, generator=gen) * (W - length + 1).float()).long()
            mask |= (t[None] >= start[:, None]) & (t[None] < (start + length)[:, None])
        d["tmask"] = mask
        return d

    def train(self, video_u8, gen: torch.Generator):
        B, W, H, Wd = video_u8.shape
        dev = video_u8.device
        d = {k: v.to(dev) for k, v in self.draws(B, W, gen).items()}
        x = video_u8.float() / 255.0
        if self.pad:
            x = F.pad(x, (self.pad,) * 4, mode="reflect")
            rows = d["oy"][:, None] + torch.arange(H, device=dev)[None]
            cols = d["ox"][:, None] + torch.arange(Wd, device=dev)[None]
            b = torch.arange(B, device=dev)[:, None, None, None]
            t = torch.arange(W, device=dev)[None, :, None, None]
            x = x[b, t, rows[:, None, :, None], cols[:, None, None, :]]
        x = torch.where(d["flip"][:, None, None, None], x.flip(-1), x)
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - m) * d["contr"][:, None, None, None] + m * d["bright"][:, None, None, None])
        x = x.clamp(0, 1)
        m = x.mean(dim=(2, 3), keepdim=True).mean(dim=1, keepdim=True)
        x = torch.where(d["tmask"][:, :, None, None], m.expand_as(x), x)
        return self.normalize(x)


def prep_audio(audio):
    """(B,T,104) fbank -> float, per-frame layer norm (no affine)."""
    a = audio.float()
    return F.layer_norm(a, a.shape[-1:])


def modality_mask(B: int, modalities: str, p_drop_audio: float, p_drop_video: float,
                  gen: torch.Generator, train: bool):
    """(B,2) bool [video, audio] present. AV training drops a modality PER BATCH with
    p_drop_audio / p_drop_video, never both (plan §4.2)."""
    v, a = "v" in modalities, "a" in modalities
    if train and v and a:
        u = float(torch.rand(1, generator=gen))
        if u < p_drop_audio:
            a = False
        elif u < p_drop_audio + p_drop_video:
            v = False
    m = torch.zeros(B, 2, dtype=torch.bool)
    m[:, 0], m[:, 1] = v, a
    return m
