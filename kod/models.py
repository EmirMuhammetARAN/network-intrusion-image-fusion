"""Small CNN branch and the three fusion heads."""

import torch
from torch import nn


class Branch(nn.Module):
    """32x32xC -> conv 16 -> pool -> conv 32 -> pool -> global average -> 32-d feature."""

    def __init__(self, in_ch=3, dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16x16
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 8x8x32
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),  # 32
            nn.Linear(32, dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class FusionNet(nn.Module):
    """One CNN branch per image type, then one of three ways to merge their features.

    concat   : [f_rgb, f_gaf, f_rp]                    -> classifier
    equal    : (f_rgb + f_gaf + f_rp) / 3              -> classifier
    adaptive : w = softmax(MLP([f_rgb, f_gaf, f_rp])), sum_i w_i * f_i -> classifier
    With a single branch every mode reduces to a plain single-image CNN.
    """

    def __init__(self, n_branches, n_classes, mode="adaptive", dim=32):
        super().__init__()
        self.mode = mode
        self.branches = nn.ModuleList(Branch(3, dim) for _ in range(n_branches))
        if mode == "adaptive" and n_branches > 1:
            self.gate = nn.Sequential(
                nn.Linear(dim * n_branches, 32), nn.ReLU(), nn.Linear(32, n_branches)
            )
        head_in = dim * n_branches if mode == "concat" else dim
        self.head = nn.Linear(head_in, n_classes)  # logits; softmax lives inside the loss
        self.last_weights = None

    def forward(self, xs):
        feats = [b(x) for b, x in zip(self.branches, xs)]
        if len(feats) == 1:
            z = feats[0]
        elif self.mode == "concat":
            z = torch.cat(feats, dim=1)
        elif self.mode == "equal":
            z = torch.stack(feats, 1).mean(1)
        else:
            w = torch.softmax(self.gate(torch.cat(feats, dim=1)), dim=1)  # (batch, n_branches)
            self.last_weights = w.detach()
            z = (w.unsqueeze(2) * torch.stack(feats, 1)).sum(1)
        return self.head(z)
