"""
regression heads on top of frozen hubert features

FormantModel = FeatureInput -> head -> de-normalisation to hz

FeatureInput z-scores each layer with training-set statistics and, when more than one layer is given, mixes them with learned softmax weights
heads see (B, T, 768) and return (B, T, 3) in target-z units
"""

import torch
import torch.nn as nn


class FeatureInput(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean)  # (L, D)
        self.register_buffer("std", std)
        n_layers = mean.shape[0]
        self.layer_logits = nn.Parameter(torch.zeros(n_layers)) if n_layers > 1 else None

    def forward(self, feats):
        # feats: (B, L, T, D)
        x = (feats - self.mean[None, :, None]) / self.std[None, :, None]
        if self.layer_logits is None:
            return x[:, 0]
        w = torch.softmax(self.layer_logits, dim=0)
        return torch.einsum("l,bltd->btd", w, x)

    def layer_weights(self):
        if self.layer_logits is None:
            return None
        return torch.softmax(self.layer_logits.detach(), dim=0).cpu()


class MLPHead(nn.Module):
    """
    frame-wise: each 20 ms frame is mapped independently
    """

    def __init__(self, input_dim=768, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x, mask):
        return self.net(x)


class _DilatedBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilation, dropout):
        super().__init__()
        self.conv = nn.Conv1d(
            channels, channels, kernel_size, dilation=dilation,
            padding=dilation * (kernel_size - 1) // 2,
        )  # fmt: skip
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        # x: (B, T, C); padded frames are zeroed so they never leak into real ones
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h = self.drop(torch.relu(self.norm(h)))
        return (x + h) * mask[..., None]


class CNNHead(nn.Module):
    """
    residual dilated 1d convolutions over time
    with kernel 3 and dilations 1, 2, 4, 8 each output frame sees +-15 frames (+-300 ms) of context
    """

    def __init__(self, input_dim=768, hidden_dim=256, n_layers=4, kernel_size=3, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [_DilatedBlock(hidden_dim, kernel_size, 2**i, dropout) for i in range(n_layers)]
        )
        self.out = nn.Linear(hidden_dim, 3)

    def forward(self, x, mask):
        h = self.proj(x) * mask[..., None]
        for block in self.blocks:
            h = block(h, mask)
        return self.out(h)


class FormantModel(nn.Module):
    def __init__(self, feature_input, head, target_mean, target_std):
        super().__init__()
        self.input = feature_input
        self.head = head
        self.register_buffer("target_mean", target_mean)  # (3,)
        self.register_buffer("target_std", target_std)

    def forward(self, feats, mask):
        """
        feats: (B, L, T, D), mask: (B, T) true on real frames -> (B, T, 3) in hz
        """
        z = self.head(self.input(feats), mask)
        return z * self.target_std + self.target_mean


def build_model(head, n_layers, feature_mean, feature_std, target_mean, target_std, cfg):
    """
    assemble a FormantModel; cfg is the TrainConfig (hidden_dim, dropout, ...)
    """
    if head == "mlp":
        h = MLPHead(hidden_dim=cfg.hidden_dim, dropout=cfg.dropout)
    elif head == "cnn":
        h = CNNHead(
            hidden_dim=cfg.hidden_dim, n_layers=cfg.cnn_layers,
            kernel_size=cfg.kernel_size, dropout=cfg.dropout,
        )  # fmt: skip
    else:
        raise ValueError(f"unknown head {head!r}, expected 'mlp' or 'cnn'")
    if feature_mean.shape[0] != n_layers:
        raise ValueError("feature stats do not match the number of layers")
    return FormantModel(FeatureInput(feature_mean, feature_std), h, target_mean, target_std)
