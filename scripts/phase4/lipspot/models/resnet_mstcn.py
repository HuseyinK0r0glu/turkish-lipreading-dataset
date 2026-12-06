"""Model 2, strong CNN (plan §4.2).

3D stem (64 ch) -> ResNet-18 (blocks 2,2,2,2; widths 64..512; grids 22,22,11,6,3) -> GAP
(512/frame) -> MS-TCN (Martinez et al. 2020: 4 residual blocks, kernels {3,5,7}, 3 x 256
channels, dilations 1,2,4,8, dropout 0.2) -> mean over time (768) -> Linear(768, K).
Embedding D = 768.
"""
import torch.nn as nn

from .base import LipModel, ModelOutput, l2
from .frontends import MSTCN, VisualResNet


class ResNetMSTCN(LipModel):
    def __init__(self, cfg: dict, n_classes: int):
        super().__init__()
        m = cfg["model"]
        self.visual = VisualResNet(m["stem_channels"], list(m["widths"]), list(m["blocks"]))
        self.tcn = MSTCN(self.visual.out_dim, m["tcn_hidden"], tuple(m["tcn_kernels"]),
                         m["tcn_layers"], m["dropout"])
        self.dim = self.tcn.out_dim
        self.drop = nn.Dropout(m["dropout"])
        self.fc = nn.Linear(self.dim, n_classes)

    def head_parameters(self):
        return list(self.fc.parameters())

    def forward(self, video, audio=None, mask=None):
        pooled = self.tcn(self.visual(video)).mean(1)
        return ModelOutput(self.fc(self.drop(pooled)), l2(pooled))
