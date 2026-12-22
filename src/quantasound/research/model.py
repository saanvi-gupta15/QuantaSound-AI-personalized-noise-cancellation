"""A modular clip-and-frame model interface with one small random-init baseline."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import nn


@dataclass(frozen=True)
class ModelSpec:
    architecture: str
    class_ids: tuple[str, ...]
    sample_rate: int = 16000
    n_mels: int = 128
    hop_length: int = 256

    def __post_init__(self) -> None:
        if not self.class_ids or len(set(self.class_ids)) != len(self.class_ids):
            raise ValueError("Model needs ordered unique class IDs")
        if min(self.sample_rate, self.n_mels, self.hop_length) <= 0:
            raise ValueError("Invalid frontend specification")


@dataclass
class ModelOutput:
    clip_logits: torch.Tensor  # batch, classes
    frame_logits: torch.Tensor  # batch, frames, classes
    embedding: torch.Tensor  # batch, dimensions; no OOD calibration implied


class AudioUnderstandingModel(Protocol):
    spec: ModelSpec

    def __call__(self, features: torch.Tensor) -> ModelOutput: ...


class SmallFrameCNN(nn.Module):
    """Light CPU feasibility baseline; class count is data-driven, not fixed at 11."""

    def __init__(self, spec: ModelSpec, width: int = 32) -> None:
        super().__init__()
        if spec.architecture != "small_frame_cnn_v1" or width < 4:
            raise ValueError("Unsupported architecture or width")
        self.spec = spec
        self.encoder = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1, bias=False), nn.BatchNorm2d(width),
            nn.ReLU(), nn.AvgPool2d((2, 1)),
            nn.Conv2d(width, width * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(width * 2), nn.ReLU(), nn.AvgPool2d((2, 1)),
        )
        self.frame_head = nn.Conv1d(width * 2, len(spec.class_ids), 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in self.modules():
            if isinstance(layer, (nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, features: torch.Tensor) -> ModelOutput:
        if features.ndim != 4 or features.shape[1] != 1 or features.shape[2] != self.spec.n_mels:
            raise ValueError("Expected [batch, 1, n_mels, frames]")
        encoded = self.encoder(features).mean(dim=2)  # preserve time resolution
        frame_logits = self.frame_head(encoded).transpose(1, 2)
        clip_logits = torch.logsumexp(frame_logits, dim=1) - math.log(frame_logits.shape[1])
        return ModelOutput(clip_logits, frame_logits, encoded.mean(dim=-1))


def build_model(spec: ModelSpec) -> nn.Module:
    if spec.architecture == "small_frame_cnn_v1":
        return SmallFrameCNN(spec)
    raise ValueError(f"No registered model architecture: {spec.architecture}")
