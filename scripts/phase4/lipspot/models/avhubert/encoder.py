"""AV-HuBERT encoder re-implemented in plain PyTorch (plan §4.2, D11; no fairseq).

Module and parameter names mirror fairseq's AVHubertModel (av_hubert/avhubert/
hubert.py, resnet.py) and wav2vec2's TransformerEncoder, so a converted checkpoint loads
with strict=True and silent mapping errors show up as missing / unexpected keys:

  feature_extractor_audio.proj                Linear(104, D)          (SubModel, no resnet)
  feature_extractor_video.resnet.frontend3D   Conv3d(1,64,(5,7,7),(1,2,2),(2,3,3)) + BN3d
                                              + PReLU(64) + MaxPool3d((1,3,3),(1,2,2),(0,1,1))
  feature_extractor_video.resnet.trunk        ResNet-18, PReLU, layer1..layer4, avgpool
  feature_extractor_video.proj                Linear(512, D)
  layer_norm                                  LayerNorm(2D) on [audio ; video] (concat fuse)
  post_extract_proj                           Linear(2D, D)
  encoder.pos_conv.0                          Conv1d(D, D, 128, pad 64, groups 16) -- the
                                              weight-normed (g, v) pair is folded into one
                                              weight at conversion -- + SamePad + GELU
  encoder.layers.N.{self_attn.{q,k,v,out}_proj, self_attn_layer_norm, fc1, fc2,
                    final_layer_norm}         pre-LN blocks (layer_norm_first), GELU
  encoder.layer_norm                          final LayerNorm (layer_norm_first)

`extract(video, audio)` reproduces AVHubertModel.extract_finetune in eval mode:
video (B, 1, T, H, W) normalised by the pretraining constants, audio (B, 104, T)
per-frame layer-normed fbank; a missing modality's features are ZEROS (as fairseq does),
and the concat order is [audio, video]. Pretraining-only tensors (mask_emb,
label_embs_concat, final_proj) are not part of this module.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..frontends import ResNet2D, act, to_frames

LARGE = dict(layers=24, dim=1024, ffn=4096, heads=16, pos_conv=128, pos_conv_groups=16,
             audio_dim=104, stem_channels=64, widths=[64, 128, 256, 512], blocks=[2, 2, 2, 2],
             relu="prelu")
BASE = dict(LARGE, layers=12, dim=768, ffn=3072, heads=12)


class ResEncoder(nn.Module):
    def __init__(self, stem_ch, widths, blocks, relu="prelu"):
        super().__init__()
        self.frontend3D = nn.Sequential(
            nn.Conv3d(1, stem_ch, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False),
            nn.BatchNorm3d(stem_ch), act(relu, stem_ch),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)))
        self.trunk = ResNet2D(stem_ch, widths, blocks, relu=relu)
        self.backend_out = widths[-1]

    def forward(self, x):
        """(B, 1, T, H, W) -> (B, T, C)"""
        B = x.shape[0]
        x = self.frontend3D(x)
        T = x.shape[2]
        return self.trunk(to_frames(x)).view(B, T, -1)


class SubModel(nn.Module):
    def __init__(self, resnet, input_dim, dim):
        super().__init__()
        self.resnet = resnet
        self.proj = nn.Linear(input_dim, dim)

    def forward(self, x):
        """video (B,1,T,H,W) or audio (B,F,T) -> (B, T, D)"""
        x = self.resnet(x) if self.resnet is not None else x.transpose(1, 2)
        return self.proj(x)


class SamePad(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.remove = 1 if k % 2 == 0 else 0

    def forward(self, x):
        return x[:, :, :-self.remove] if self.remove else x


class SelfAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x, key_padding_mask=None):
        B, T, D = x.shape
        h = self.heads
        q = self.q_proj(x).view(B, T, h, D // h).transpose(1, 2)
        k = self.k_proj(x).view(B, T, h, D // h).transpose(1, 2)
        v = self.v_proj(x).view(B, T, h, D // h).transpose(1, 2)
        mask = None
        if key_padding_mask is not None:
            mask = ~key_padding_mask[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out_proj(y.transpose(1, 2).reshape(B, T, D))


class EncoderLayer(nn.Module):
    """wav2vec2 TransformerSentenceEncoderLayer with layer_norm_first=True."""

    def __init__(self, dim, ffn, heads, dropout=0.1, attn_dropout=0.1, act_dropout=0.0):
        super().__init__()
        self.self_attn = SelfAttention(dim, heads, attn_dropout)
        self.self_attn_layer_norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ffn)
        self.fc2 = nn.Linear(ffn, dim)
        self.final_layer_norm = nn.LayerNorm(dim)
        self.dropout1, self.dropout2, self.dropout3 = (nn.Dropout(dropout), nn.Dropout(act_dropout),
                                                       nn.Dropout(dropout))

    def forward(self, x, pad=None):
        r = x
        x = self.dropout1(self.self_attn(self.self_attn_layer_norm(x), pad))
        x = r + x
        r = x
        x = self.dropout2(F.gelu(self.fc1(self.final_layer_norm(x))))
        return r + self.dropout3(self.fc2(x))


class TransformerEncoder(nn.Module):
    def __init__(self, dim, ffn, heads, layers, pos_conv, pos_groups, dropout=0.1):
        super().__init__()
        conv = nn.Conv1d(dim, dim, pos_conv, padding=pos_conv // 2, groups=pos_groups)
        std = math.sqrt(4 / (pos_conv * dim))
        nn.init.normal_(conv.weight, 0, std)
        nn.init.zeros_(conv.bias)
        self.pos_conv = nn.Sequential(conv, SamePad(pos_conv), nn.GELU())
        self.layers = nn.ModuleList(EncoderLayer(dim, ffn, heads, dropout, dropout)
                                    for _ in range(layers))
        self.layer_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, pad=None):
        if pad is not None:
            x = x.masked_fill(pad[..., None], 0)
        x = x + self.pos_conv(x.transpose(1, 2)).transpose(1, 2)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x, pad)
        return self.layer_norm(x)


class AVHubertEncoder(nn.Module):
    def __init__(self, arch: dict, dropout=0.1):
        super().__init__()
        a = dict(LARGE, **{k: v for k, v in arch.items() if k in LARGE})
        D = a["dim"]
        self.dim = D
        self.feature_extractor_audio = SubModel(None, a["audio_dim"], D)
        res = ResEncoder(a["stem_channels"], list(a["widths"]), list(a["blocks"]), a["relu"])
        self.feature_extractor_video = SubModel(res, res.backend_out, D)
        self.layer_norm = nn.LayerNorm(2 * D)
        self.post_extract_proj = nn.Linear(2 * D, D)
        self.dropout_input = nn.Dropout(dropout)
        self.encoder = TransformerEncoder(D, a["ffn"], a["heads"], a["layers"], a["pos_conv"],
                                          a["pos_conv_groups"], dropout)

    def extract(self, video=None, audio=None, modality_mask=None, pad=None):
        """-> (B, T, D). video (B,1,T,H,W); audio (B,F,T); missing modality -> zeros."""
        if video is None and audio is None:
            raise ValueError("AV-HuBERT needs at least one modality")
        fv = self.feature_extractor_video(video) if video is not None else None
        fa = self.feature_extractor_audio(audio) if audio is not None else None
        ref = fv if fv is not None else fa
        if fv is None:
            fv = ref.new_zeros(ref.shape)
        if fa is None:
            fa = ref.new_zeros(ref.shape)
        if modality_mask is not None:                 # per-sample modality presence
            fv = fv * modality_mask[:, 0, None, None].to(fv.dtype)
            fa = fa * modality_mask[:, 1, None, None].to(fa.dtype)
        x = self.layer_norm(torch.cat([fa, fv], dim=-1))
        x = self.dropout_input(self.post_extract_proj(x))
        return self.encoder(x, pad)
