"""Model 1, lower bound (plan §4.2).

Conv3d(1,32,(5,7,7),s(1,2,2),p(2,3,3)) + BN + ReLU + MaxPool(1,3,3) -> 22x22
-> 3 BasicBlocks 32-64-128-256, stride 2 each (22 -> 11 -> 6 -> 3) -> GAP (256/frame)
-> 2-layer BiGRU(256) -> mean over time (512) -> Linear(512, K). Embedding D = 512.
"""
import torch.nn as nn

from .base import LipModel, ModelOutput, l2
from .frontends import VisualResNet


class Conv3dBiGRU(LipModel):
    def __init__(self, cfg: dict, n_classes: int):
        super().__init__()
        m = cfg["model"]
        widths = list(m["widths"])
        self.visual = VisualResNet(m["stem_channels"], widths, [1] * len(widths),
                                   strides=[2] * len(widths))
        self.gru = nn.GRU(self.visual.out_dim, m["gru_hidden"], num_layers=m["gru_layers"],
                          batch_first=True, bidirectional=True,
                          dropout=m.get("dropout", 0.0) if m["gru_layers"] > 1 else 0.0)
        self.drop = nn.Dropout(m.get("dropout", 0.0))
        self.dim = 2 * m["gru_hidden"]
        self.fc = nn.Linear(self.dim, n_classes)

    def head_parameters(self):
        return list(self.fc.parameters())

    def forward(self, video, audio=None, mask=None):
        f = self.visual(video)
        h, _ = self.gru(f)
        pooled = h.mean(1)
        return ModelOutput(self.fc(self.drop(pooled)), l2(pooled))
