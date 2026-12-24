"""Custom randomly initialized multi-label CNN; no model downloads or hubs."""
from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class QuantaSoundCNN(nn.Module):
    """Four-block CNN with one independent logit per registered sound class."""
    def __init__(self, num_classes: int, dropout: float = 0.3,
                 pooling: str = "avg") -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be positive")
        if pooling not in {"avg", "avg_max"}:
            raise ValueError("pooling must be 'avg' or 'avg_max'")
        self.pooling = pooling
        self.features = nn.Sequential(
            ConvBlock(1, 32), ConvBlock(32, 64),
            ConvBlock(64, 128), ConvBlock(128, 256),
            nn.AdaptiveAvgPool2d((1, 1)) if pooling == "avg" else nn.Identity(),
        )
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1)) if pooling == "avg_max" else None
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1)) if pooling == "avg_max" else None
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                        nn.Linear(512 if pooling == "avg_max" else 256, num_classes))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        if self.pooling == "avg_max":
            # Retain both sustained energy and short peaks for the experimental profile.
            features = torch.cat((self.avg_pool(features), self.max_pool(features)), dim=1)
        return self.classifier(features)
