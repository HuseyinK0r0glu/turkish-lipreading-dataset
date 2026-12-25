"""Model 3, SwinLip-style encoder trained from scratch (plan §4.2, D5) + model 2's MS-TCN.

No public SwinLip weights were found, so this is an in-tree "-style" implementation:
  3D stem (32 ch, Conv3d (5,7,7) stride (1,2,2) + BN + ReLU, NO max-pool) -> 44x44
  -> patch-embed 2x2 (Conv2d 32 -> 64, stride 2) + LayerNorm -> 22x22 tokens
  -> stage 1: dim 64, depth 2, heads 2, window 11 (2x2 windows), shift 5 in alternate blocks
  -> patch merging 22 -> 11: dim 128, depth 2, heads 4, window 11 (one window, no shift)
  -> patch merging with pad 11 -> 12 -> 6x6: dim 256, depth 4, heads 8, window 6
  (the 4th Swin stage is omitted, as in SwinLip) -> mean over tokens per frame (256)
  -> MS-TCN (768) -> mean over time -> Linear(768, K). Embedding D = 768.
The plan's "3D stem -> patch-embed 2x2 -> 22x22 tokens" is only consistent without the
stem's max-pool (88 -> 44 -> 22), so the stem here has none.
Swin blocks: pre-norm windowed MHSA with a learned relative position bias, the shifted-
window attention mask, MLP ratio 4, stochastic depth (drop-path 0.1, linear over blocks).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import LipModel, ModelOutput, l2
from .frontends import MSTCN, Stem3D, to_frames


def drop_path(x, p, training):
    if p == 0.0 or not training:
        return x
    keep = torch.rand(x.shape[0], *([1] * (x.ndim - 1)), device=x.device) >= p
    return x * keep / (1 - p)


def window_partition(x, ws):
    """(B, H, W, C) -> (B * nW, ws*ws, C)"""
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(-1, ws * ws, C)


def window_reverse(w, ws, B, H, W):
    C = w.shape[-1]
    x = w.view(B, H // ws, W // ws, ws, ws, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, H, W, C)


class WindowAttention(nn.Module):
    def __init__(self, dim, heads, ws):
        super().__init__()
        self.heads, self.ws = heads, ws
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(torch.zeros((2 * ws - 1) ** 2, heads))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)
        c = torch.stack(torch.meshgrid(torch.arange(ws), torch.arange(ws), indexing="ij")).flatten(1)
        rel = (c[:, :, None] - c[:, None, :]).permute(1, 2, 0) + (ws - 1)
        self.register_buffer("rel_index", rel[..., 0] * (2 * ws - 1) + rel[..., 1],
                             persistent=False)

    def forward(self, x, mask=None):
        Bw, N, C = x.shape
        h = self.heads
        qkv = self.qkv(x).view(Bw, N, 3, h, C // h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # A 4-D mask that is contiguous in its last dim lets SDPA use its memory-efficient
        # kernel; otherwise it silently falls back to the math kernel (same result, but
        # 15.1 instead of 12.4 GB at batch 64, too close to the A4000's 16 GB).
        bias = self.rel_bias[self.rel_index.reshape(-1)].view(N, N, -1).permute(2, 0, 1)
        bias = bias.contiguous().to(q.dtype)
        if mask is not None:                       # (nW,N,N) shift mask, windows batch-major
            nW = mask.shape[0]
            add = bias[None] + mask[:, None].to(q.dtype)             # (nW, h, N, N)
            add = add[None].expand(Bw // nW, -1, -1, -1, -1).reshape(Bw, h, N, N)
        else:
            add = bias[None].expand(Bw, -1, -1, -1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=add)
        return self.proj(y.transpose(1, 2).reshape(Bw, N, C))


class SwinBlock(nn.Module):
    def __init__(self, dim, heads, ws, shift, res, dp):
        super().__init__()
        self.ws, self.shift, self.res, self.dp = ws, shift, res, dp
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, heads, ws)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        if shift:
            H = W = res
            img = torch.zeros(1, H, W, 1)
            cnt = 0
            for hs in (slice(0, -ws), slice(-ws, -shift), slice(-shift, None)):
                for wsl in (slice(0, -ws), slice(-ws, -shift), slice(-shift, None)):
                    img[:, hs, wsl, :] = cnt
                    cnt += 1
            mw = window_partition(img, ws).squeeze(-1)
            m = mw[:, None, :] - mw[:, :, None]
            self.register_buffer("mask", m.masked_fill(m != 0, -100.0).masked_fill(m == 0, 0.0),
                                 persistent=False)
        else:
            self.mask = None

    def forward(self, x):
        B, L, C = x.shape
        H = W = self.res
        h = self.norm1(x).view(B, H, W, C)
        if self.shift:
            h = torch.roll(h, (-self.shift, -self.shift), (1, 2))
        w = self.attn(window_partition(h, self.ws), self.mask)
        h = window_reverse(w, self.ws, B, H, W)
        if self.shift:
            h = torch.roll(h, (self.shift, self.shift), (1, 2))
        x = x + drop_path(h.reshape(B, L, C), self.dp, self.training)
        return x + drop_path(self.mlp(self.norm2(x)), self.dp, self.training)


class PatchMerging(nn.Module):
    """2x2 neighbourhood -> 4C -> Linear(4C, C_out) (2C in Swin); odd sides are
    zero-padded (11 -> 12)."""

    def __init__(self, dim, out_dim, res):
        super().__init__()
        self.res = res
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, out_dim, bias=False)

    def forward(self, x):
        B, L, C = x.shape
        x = x.view(B, self.res, self.res, C)
        if self.res % 2:
            x = F.pad(x, (0, 0, 0, 1, 0, 1))
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], -1)
        return self.reduction(self.norm(x.view(B, -1, 4 * C)))


class SwinLip(LipModel):
    def __init__(self, cfg: dict, n_classes: int):
        super().__init__()
        m = cfg["model"]
        dims, depths, heads, wins = (list(m[k]) for k in ("dims", "depths", "heads", "windows"))
        self.stem = Stem3D(m["stem_channels"], maxpool=False)
        self.patch = nn.Conv2d(m["stem_channels"], dims[0], 2, 2)
        self.patch_norm = nn.LayerNorm(dims[0])
        total = sum(depths)
        dpr = [x.item() for x in torch.linspace(0, float(m.get("drop_path", 0.1)), total)]
        res, i, stages = 22, 0, []
        for s, (d, n, h, ws) in enumerate(zip(dims, depths, heads, wins)):
            if s > 0:
                stages.append(PatchMerging(dims[s - 1], d, res))
                res = (res + 1) // 2
            ws = min(ws, res)
            for j in range(n):
                shift = int(m.get("shift", 5)) if (s == 0 and j % 2 == 1 and ws < res) else 0
                stages.append(SwinBlock(d, h, ws, shift, res, dpr[i]))
                i += 1
        self.stages = nn.Sequential(*stages)
        self.norm = nn.LayerNorm(dims[-1])
        self.tcn = MSTCN(dims[-1], m["tcn_hidden"], tuple(m["tcn_kernels"]), m["tcn_layers"],
                         m["dropout"])
        self.dim = self.tcn.out_dim
        self.drop = nn.Dropout(m["dropout"])
        self.fc = nn.Linear(self.dim, n_classes)
        self.apply(self._init)

    @staticmethod
    def _init(mod):
        if isinstance(mod, nn.Linear):
            nn.init.trunc_normal_(mod.weight, std=0.02)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

    def head_parameters(self):
        return list(self.fc.parameters())

    def forward(self, video, audio=None, mask=None):
        B, T = video.shape[:2]
        x = self.patch(to_frames(self.stem(video)))             # (B*T, C, 22, 22)
        x = self.patch_norm(x.flatten(2).transpose(1, 2))       # (B*T, 484, C)
        x = self.norm(self.stages(x)).mean(1).view(B, T, -1)
        pooled = self.tcn(x).mean(1)
        return ModelOutput(self.fc(self.drop(pooled)), l2(pooled))
