"""Visual front-ends and the MS-TCN head, in-tree (no torchvision; plan §2, D10).

Stem3D     Conv3d(1, C, (5,7,7), stride (1,2,2), pad (2,3,3)) + BN + ReLU/PReLU
           [+ MaxPool3d((1,3,3), (1,2,2), (0,1,1))]: 88x88 -> 44x44 (-> 22x22)
ResNet2D   per-frame ResNet of BasicBlocks (ResNet-18 = blocks (2,2,2,2), widths
           64..512; the first stage keeps the resolution, later ones stride 2), global
           average pool -> (B, T, C). Layout and names follow the lip-reading ResNet
           (Martinez 2020 / AV-HuBERT's resnet.py), so the AV-HuBERT port can reuse it.
MSTCN      multi-scale TCN (Martinez et al. 2020): residual blocks of parallel dilated
           temporal convolutions with kernels {3,5,7} (hidden each, concatenated),
           dilation 2**layer, symmetric ("same") padding, dropout.
"""
import torch
import torch.nn as nn


def act(kind: str, ch: int):
    return nn.PReLU(num_parameters=ch) if kind == "prelu" else nn.ReLU(inplace=True)


class Stem3D(nn.Module):
    def __init__(self, out_ch: int, maxpool: bool = True, relu: str = "relu"):
        super().__init__()
        layers = [nn.Conv3d(1, out_ch, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False),
                  nn.BatchNorm3d(out_ch), act(relu, out_ch)]
        if maxpool:
            layers.append(nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)))
        self.frontend3D = nn.Sequential(*layers)
        self.out_ch = out_ch

    def forward(self, video):
        """(B, T, H, W) -> (B, C, T, H', W')"""
        return self.frontend3D(video.unsqueeze(1))


def to_frames(x):
    """(B, C, T, H, W) -> (B*T, C, H, W)"""
    B, C, T, H, W = x.shape
    return x.transpose(1, 2).reshape(B * T, C, H, W)


def conv3x3(i, o, stride=1):
    return nn.Conv2d(i, o, 3, stride, 1, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, relu="relu"):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu1 = act(relu, planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu2 = act(relu, planes)
        self.downsample = None
        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(nn.Conv2d(inplanes, planes, 1, stride, bias=False),
                                            nn.BatchNorm2d(planes))

    def forward(self, x):
        res = x if self.downsample is None else self.downsample(x)
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu2(out + res)


class ResNet2D(nn.Module):
    """layer1..layerN + global average pool; strides (1, 2, 2, ...) unless given."""

    def __init__(self, in_ch, widths, blocks, strides=None, relu="relu"):
        super().__init__()
        strides = strides or [1] + [2] * (len(widths) - 1)
        self.inplanes = in_ch
        for i, (w, n, s) in enumerate(zip(widths, blocks, strides)):
            layers = []
            for j in range(n):
                layers.append(BasicBlock(self.inplanes, w, s if j == 0 else 1, relu))
                self.inplanes = w
            setattr(self, f"layer{i + 1}", nn.Sequential(*layers))
        self.n_layers = len(widths)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = widths[-1]
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        for i in range(self.n_layers):
            x = getattr(self, f"layer{i + 1}")(x)
        return self.avgpool(x).flatten(1)


class VisualResNet(nn.Module):
    """Stem3D + ResNet2D -> per-frame features (B, T, C)."""

    def __init__(self, stem_ch, widths, blocks, strides=None, relu="relu"):
        super().__init__()
        self.stem = Stem3D(stem_ch, maxpool=True, relu=relu)
        self.trunk = ResNet2D(stem_ch, widths, blocks, strides, relu)
        self.out_dim = self.trunk.out_dim

    def forward(self, video):
        B, T = video.shape[:2]
        x = to_frames(self.stem(video))
        return self.trunk(x).view(B, T, -1)


class _Branch(nn.Module):
    def __init__(self, i, o, k, d, dropout):
        super().__init__()
        pad = (k - 1) * d // 2
        self.conv = nn.Conv1d(i, o, k, padding=pad, dilation=d, bias=False)
        self.bn = nn.BatchNorm1d(o)
        self.act = nn.PReLU(o)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class MSTCNBlock(nn.Module):
    def __init__(self, in_ch, hidden, kernels, dilation, dropout):
        super().__init__()
        out = hidden * len(kernels)
        self.b1 = nn.ModuleList(_Branch(in_ch, hidden, k, dilation, dropout) for k in kernels)
        self.b2 = nn.ModuleList(_Branch(out, hidden, k, dilation, dropout) for k in kernels)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_ch, out, 1) if in_ch != out else nn.Identity()
        self.act = nn.PReLU(out)

    def forward(self, x):
        y = self.drop(torch.cat([b(x) for b in self.b1], 1))
        y = self.drop(torch.cat([b(y) for b in self.b2], 1))
        return self.act(y + self.res(x))


class MSTCN(nn.Module):
    """(B, T, C_in) -> (B, T, hidden * len(kernels))"""

    def __init__(self, in_dim, hidden=256, kernels=(3, 5, 7), layers=4, dropout=0.2):
        super().__init__()
        blocks, ch = [], in_dim
        for i in range(layers):
            blocks.append(MSTCNBlock(ch, hidden, kernels, 2 ** i, dropout))
            ch = hidden * len(kernels)
        self.blocks = nn.Sequential(*blocks)
        self.out_dim = ch

    def forward(self, x):
        return self.blocks(x.transpose(1, 2)).transpose(1, 2)
