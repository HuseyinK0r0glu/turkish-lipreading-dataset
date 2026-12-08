"""Model 4, audio-visual keyword transformer, "-style", from scratch (plan §4.2).

Branches (both heads):
  visual  3D stem + ResNet-18 (as model 2) -> Linear(512, d) -> + sinusoidal positions
          -> L-layer pre-LN transformer (d, heads, ffn)
  audio   fbank (104) -> Linear(104, d) -> + sinusoidal positions -> L-layer transformer
Sinusoidal positions extrapolate to sentence lengths (word windows are 19-49 frames,
sentences up to 200), which the native spotting path needs.

head = "class_queries" (default, plan §4.2)
  K learnable class queries; one cross-attention layer per branch -> per-class outputs ->
  per-class score -> branch logits z_v, z_a; decision fusion z = g_v z_v + g_a z_a with a
  softmax gate from the pooled branch features (a missing modality gets gate 0);
  A[k, t] = cross-attention of class k over time (mean over heads) is kept for
  localisation (avkt_native.py).
head = "cls_token" (the paper: Li, Ren et al., CAAI TIT 2024, §3.2-3.4)
  one learnable CLS token prepended per branch; MLP head d-512-128-K on the CLS output;
  fusion Linear(2K, K) over [z_a; z_v] (a dropped branch's logits are zeroed); the
  localisation map is the last layer's self-attention averaged over queries,
  class-agnostic (the same map for every class).
Loss: CE(fused) + w * (CE_v + CE_a), each branch term masked when that modality was
dropped (labels are audio-derived: plan §0.4). Embedding: [mean V ; mean A] (2d), or the
present branch alone (d) for V-only / A-only inference.
Differences from the paper are listed in plans/PHASE4_PLAN.md (Deviations).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import LipModel, ModelOutput, l2
from .frontends import VisualResNet


def sinusoidal(T, d, device):
    pos = torch.arange(T, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32)
                    * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: d // 2])
    return pe


class Block(nn.Module):
    """Pre-LN transformer block that can return its attention weights."""

    def __init__(self, d, heads, ffn, dropout):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(ffn, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, need_attn=False):
        B, T, D = x.shape
        h = self.heads
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, h, D // h).permute(2, 0, 3, 1, 4)
        if need_attn:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(D // h)
            att = att.softmax(-1)
            y = self.drop(att) @ v
        else:
            att = None
            y = F.scaled_dot_product_attention(q, k, v,
                                               dropout_p=self.drop.p if self.training else 0.0)
        x = x + self.drop(self.out(y.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.mlp(self.norm2(x))), att


class Branch(nn.Module):
    def __init__(self, in_dim, d, heads, ffn, layers, dropout, positions, cls_token):
        super().__init__()
        self.proj = nn.Linear(in_dim, d)
        self.blocks = nn.ModuleList(Block(d, heads, ffn, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.positions = positions
        self.cls = nn.Parameter(torch.zeros(1, 1, d)) if cls_token else None
        if cls_token:
            nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x, need_attn=False):
        x = self.proj(x)
        if self.positions == "sinusoidal":
            x = x + sinusoidal(x.shape[1], x.shape[2], x.device)[None]
        if self.cls is not None:
            x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1)
        att = None
        for i, b in enumerate(self.blocks):
            x, a = b(x, need_attn and i == len(self.blocks) - 1)
            att = a if a is not None else att
        return self.norm(x), att


class ClassQueryHead(nn.Module):
    """K learnable class queries, one cross-attention layer, per-class scores."""

    def __init__(self, d, heads, K, dropout):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(K, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.w = nn.Parameter(torch.randn(K, d) * 0.02)
        self.b = nn.Parameter(torch.zeros(K))

    def forward(self, seq):
        q = self.queries[None].expand(len(seq), -1, -1)
        o, A = self.attn(q, seq, seq, need_weights=True, average_attn_weights=True)
        o = self.norm(o + q)
        return (o * self.w[None]).sum(-1) + self.b, A          # (B,K), (B,K,T)


class AVKT(LipModel):
    modalities = ("v", "a")

    def __init__(self, cfg: dict, n_classes: int):
        super().__init__()
        m = cfg["model"]
        d, h, ffn, L, p = m["d_model"], m["heads"], m["ffn"], m["layers"], m.get("dropout", 0.1)
        self.head_kind = m.get("head", "class_queries")
        if self.head_kind not in ("class_queries", "cls_token"):
            raise SystemExit("avkt: model.head must be class_queries or cls_token")
        pos = m.get("positions", "sinusoidal")
        cls = self.head_kind == "cls_token"
        self.visual = VisualResNet(m["stem_channels"], list(m["widths"]), list(m["blocks"]))
        self.vbranch = Branch(self.visual.out_dim, d, h, ffn, L, p, pos, cls)
        self.abranch = Branch(m.get("audio_dim", 104), d, h, ffn, L, p, pos, cls)
        self.d, self.K = d, n_classes
        if cls:
            mlp = lambda: nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Linear(512, 128),  # noqa
                                        nn.ReLU(), nn.Linear(128, n_classes))
            self.vhead, self.ahead = mlp(), mlp()
            self.fusion = nn.Linear(2 * n_classes, n_classes)
        else:
            self.vhead = ClassQueryHead(d, h, n_classes, p)
            self.ahead = ClassQueryHead(d, h, n_classes, p)
            self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2))

    def head_parameters(self):
        return []

    def _branch(self, which, x, need_attn):
        branch = self.vbranch if which == "v" else self.abranch
        head = self.vhead if which == "v" else self.ahead
        seq, att = branch(x, need_attn)
        if self.head_kind == "cls_token":
            z = head(seq[:, 0])
            pooled = seq[:, 0]
            A = None
            if att is not None:                       # (B,h,T+1,T+1) -> frames only
                a = att.mean(1)[:, 1:, 1:].mean(1)    # average over queries (paper §3.4)
                A = a[:, None, :].expand(-1, self.K, -1)
            return z, pooled, A
        z, A = head(seq)
        return z, seq.mean(1), A

    def forward(self, video, audio=None, mask=None, need_attn=False):
        B = (video if video is not None else audio).shape[0]
        dev = (video if video is not None else audio).device
        if mask is None:
            mask = torch.zeros(B, 2, dtype=torch.bool, device=dev)
            mask[:, 0], mask[:, 1] = video is not None, audio is not None
        mask = mask.to(dev)
        extras, zs, pooled = {}, {}, {}
        if video is not None:
            zs["v"], pooled["v"], extras["attn_v"] = self._branch("v", self.visual(video), need_attn)
        if audio is not None:
            zs["a"], pooled["a"], extras["attn_a"] = self._branch("a", audio, need_attn)
        zero_z = next(iter(zs.values())).new_zeros(B, self.K)
        zero_p = next(iter(pooled.values())).new_zeros(B, self.d)
        zv, za = zs.get("v", zero_z), zs.get("a", zero_z)
        pv, pa = pooled.get("v", zero_p), pooled.get("a", zero_p)
        mv = mask[:, 0:1].to(zv.dtype) * float("v" in zs)
        ma = mask[:, 1:2].to(za.dtype) * float("a" in zs)
        if self.head_kind == "cls_token":
            logits = self.fusion(torch.cat([za * ma, zv * mv], 1))
        else:
            g = self.gate(torch.cat([pv * mv, pa * ma], 1))
            g = g.masked_fill(torch.cat([mv, ma], 1) == 0, float("-inf")).softmax(1)
            logits = g[:, :1] * zv + g[:, 1:] * za
            extras["gate"] = g
        extras.update(logits_v=zv, logits_a=za, present=torch.cat([mv, ma], 1) > 0)
        parts = [p for k, p in (("v", pv), ("a", pa)) if k in pooled]
        return ModelOutput(logits, l2(torch.cat(parts, 1)), extras)

    def loss(self, out, labels, mask, smoothing, branch_weight):
        loss = F.cross_entropy(out.logits.float(), labels, label_smoothing=smoothing)
        parts = {"fused": float(loss.detach())}
        present = out.extras["present"]
        for j, key in enumerate(("logits_v", "logits_a")):
            m = present[:, j].float()
            if m.sum() == 0:
                continue                              # modality dropped: no branch loss
            ce = F.cross_entropy(out.extras[key].float(), labels, label_smoothing=smoothing,
                                 reduction="none")
            term = (ce * m).sum() / m.sum()
            loss = loss + branch_weight * term
            parts[key] = float(term.detach())
        return loss, parts
