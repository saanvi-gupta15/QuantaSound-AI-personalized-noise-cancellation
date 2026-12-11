"""Manifest-backed dataset for team-trained QuantaSound models."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.io import wavfile
from torch.utils.data import Dataset

from .features import log_mel_spectrogram


def load_taxonomy(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows or len({row["class_id"] for row in rows}) != len(rows):
        raise ValueError("Taxonomy must contain unique class IDs")
    return rows


def load_manifest(path: Path) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen: dict[str, str] = {}
    recording_ids: set[str] = set()
    for row in records:
        required = {"recording_id", "group_id", "audio_uri", "labels", "label_completeness", "split"}
        if not required.issubset(row):
            raise ValueError(f"Manifest row missing fields: {sorted(required - row.keys())}")
        if not row["group_id"] or not row["recording_id"]:
            raise ValueError("recording_id and group_id must be non-empty")
        if row["recording_id"] in recording_ids:
            raise ValueError(f"Duplicate recording ID: {row['recording_id']}")
        recording_ids.add(row["recording_id"])
        if row["label_completeness"] not in {"complete", "weak"}:
            raise ValueError("label_completeness must be complete or weak")
        if row["label_completeness"] == "weak" and "observed_labels" not in row:
            raise ValueError("Weakly labeled rows must list observed_labels")
        if row["label_completeness"] == "complete" and "observed_labels" in row:
            raise ValueError("Complete rows observe every class; omit observed_labels")
        if not set(row["labels"]).issubset(set(row.get("observed_labels", row["labels"]))):
            raise ValueError("Every positive label must be included in observed_labels")
        previous = seen.setdefault(row["group_id"], row["split"])
        if previous != row["split"]:
            raise ValueError(f"Group {row['group_id']} leaks across splits")
    return records


class ManifestAudioDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], taxonomy: list[dict[str, str]], split: str,
                 audio_root: Path | None = None) -> None:
        self.records = [r for r in records if r["split"] == split]
        self.class_ids = [r["class_id"] for r in taxonomy]
        self.class_to_index = {class_id: i for i, class_id in enumerate(self.class_ids)}
        self.taxonomy = taxonomy
        self.base_dir = audio_root or Path.cwd()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.records[index]
        path = Path(row["audio_uri"])
        if not path.is_absolute():
            path = self.base_dir / path
        rate, audio = wavfile.read(path)
        if np.issubdtype(audio.dtype, np.integer):
            scale = max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
            audio = audio.astype(np.float32) / scale
        else:
            audio = audio.astype(np.float32)
        features = log_mel_spectrogram(audio, int(rate))
        target = torch.zeros(len(self.class_ids), dtype=torch.float32)
        observed = torch.zeros(len(self.class_ids), dtype=torch.float32)
        known_ids = self.class_ids if row["label_completeness"] == "complete" else row["observed_labels"]
        for class_id in known_ids:
            if class_id not in self.class_to_index:
                raise ValueError(f"Unknown observed taxonomy class ID: {class_id}")
            observed[self.class_to_index[class_id]] = 1.0
        for class_id in row["labels"]:
            if class_id not in self.class_to_index:
                raise ValueError(f"Unknown taxonomy class ID: {class_id}")
            target[self.class_to_index[class_id]] = 1.0
        return features, target, observed
