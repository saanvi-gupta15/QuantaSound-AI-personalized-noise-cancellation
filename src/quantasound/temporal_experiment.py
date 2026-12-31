"""ML-only heads over the active focused CNN's frozen convolutional encoder.

The temporal head uses clip-level masked supervision. Its frame activations
are not independently verified event-time predictions.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .model import QuantaSoundCNN


class FrozenFocusedEncoder(nn.Module):
    """Reuse the active 11-class CNN blocks and retain their 15 time steps."""

    def __init__(self, checkpoint: dict) -> None:
        super().__init__()
        if checkpoint.get("num_classes") != 11 or checkpoint.get("pooling", "avg") != "avg":
            raise ValueError("Expected the active 11-class average-pooling CNN")
        cnn = QuantaSoundCNN(11)
        cnn.load_state_dict(checkpoint["model_state_dict"])
        self.blocks = nn.Sequential(*list(cnn.features.children())[:-1]).eval()
        for parameter in self.blocks.parameters():
            parameter.requires_grad_(False)

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        # [batch, 256, 8, 15] -> [batch, 15, 256]; no temporal averaging.
        return self.blocks(log_mel).mean(dim=2).transpose(1, 2)


class BaseResidualHead(nn.Module):
    def __init__(self, checkpoint: dict) -> None:
        super().__init__()
        state = checkpoint["model_state_dict"]
        self.base = nn.Linear(256, 11)
        self.base.weight.data.copy_(state["classifier.2.weight"])
        self.base.bias.data.copy_(state["classifier.2.bias"])
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def baseline_logits(self, sequence: torch.Tensor) -> torch.Tensor:
        if sequence.ndim != 3 or sequence.shape[-1] != 256:
            raise ValueError("Expected [batch, time, 256] encoder features")
        return self.base(sequence.mean(dim=1))


class ClipResidualHead(BaseResidualHead):
    """The active clip classifier with a trainable, zero-initialized correction."""

    def __init__(self, checkpoint: dict) -> None:
        super().__init__(checkpoint)
        self.correction = nn.Linear(256, 11)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        pooled = sequence.mean(dim=1)
        return self.base(pooled) + self.correction(pooled)


class TemporalResidualHead(BaseResidualHead):
    """Bidirectional GRU with frame logits and log-mean-exp clip aggregation."""

    def __init__(self, checkpoint: dict, hidden_size: int = 64) -> None:
        super().__init__(checkpoint)
        self.recurrent = nn.GRU(256, hidden_size, batch_first=True, bidirectional=True)
        self.frame_correction = nn.Linear(2 * hidden_size, 11)
        nn.init.zeros_(self.frame_correction.weight)
        nn.init.zeros_(self.frame_correction.bias)

    def frame_logits(self, sequence: torch.Tensor) -> torch.Tensor:
        baseline = self.baseline_logits(sequence)
        frames, _ = self.recurrent(sequence)
        return baseline[:, None, :] + self.frame_correction(frames)

    def frame_scores(self, sequence: torch.Tensor) -> torch.Tensor:
        """Research activations; no independently verified event-time meaning."""
        return torch.sigmoid(self.frame_logits(sequence))

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        frames = self.frame_logits(sequence)
        return torch.logsumexp(frames, dim=1) - math.log(frames.shape[1])
