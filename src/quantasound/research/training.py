"""Reproducible, non-deployed training on verified exact-window labels only."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .metrics import multilabel_metrics
from .model import ModelSpec, SmallFrameCNN
from .preprocess import read_wav_mono
from .records import audit_records, label_vectors, read_jsonl
from quantasound.features import log_mel_spectrogram


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def masked_bce(logits: torch.Tensor, target: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    if logits.shape != target.shape or logits.shape != observed.shape:
        raise ValueError("Logits, target and observed mask shapes differ")
    known = observed.to(dtype=logits.dtype)
    if not bool((known > 0).any()):
        raise ValueError("Batch has no verified labels")
    loss = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (loss * known).sum() / known.sum()


class VerifiedCropDataset(Dataset):
    """Full fidelity WAV feature loader; weak tags never become crop targets."""

    def __init__(self, records: list[dict[str, Any]], class_ids: list[str], repo: Path,
                 split: str, window_s: float = 4.0) -> None:
        self.class_ids = class_ids
        self.repo = repo.resolve()
        self.window_s = window_s
        self.examples = []
        for row in records:
            if row["split"] != split:
                continue
            target, mask = label_vectors(row, class_ids, scope="exact_crop")
            if not any(mask):
                continue
            start = row.get("crop_start_s")
            length = row.get("crop_duration_s")
            if start is None or length is None or abs(float(length) - window_s) > 1e-6:
                raise ValueError(f"Verified crop must specify its exact {window_s:g}s interval: {row['recording_id']}")
            if start < 0 or start + length > row["duration_s"] + 1e-6:
                raise ValueError("Crop interval outside audio")
            self.examples.append((row, target, mask))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int):
        row, target, mask = self.examples[index]
        path = (self.repo / row["audio_uri"]).resolve()
        try:
            path.relative_to(self.repo)
        except ValueError as error:
            raise ValueError("Audio URI escapes repository") from error
        audio = read_wav_mono(path, 16000)
        start = round(row["crop_start_s"] * 16000)
        end = start + round(self.window_s * 16000)
        if end > len(audio) + 1:
            raise ValueError("Verified crop exceeds decoded audio")
        features = log_mel_spectrogram(audio[start:end], 16000, self.window_s)
        return features, torch.tensor(target, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32)


def select_thresholds(truth: np.ndarray, score: np.ndarray, observed: np.ndarray,
                      grid: np.ndarray | None = None) -> np.ndarray:
    """Validation-only threshold selection; unsupported classes stay at 0.5."""
    grid = np.asarray(grid if grid is not None else np.linspace(0.05, 0.95, 19), dtype=float)
    if truth.shape != score.shape or truth.shape != observed.shape or truth.ndim != 2:
        raise ValueError("Validation arrays must share [records, classes] shape")
    result = np.full(truth.shape[1], 0.5)
    for j in range(truth.shape[1]):
        known = observed[:, j].astype(bool)
        if not np.any(truth[known, j] == 1) or not np.any(truth[known, j] == 0):
            continue
        best = -1.0
        for threshold in grid:
            calls = score[known, j] >= threshold
            actual = truth[known, j] == 1
            tp = int(np.sum(calls & actual)); fp = int(np.sum(calls & ~actual)); fn = int(np.sum(~calls & actual))
            f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
            if f1 > best:
                best, result[j] = f1, float(threshold)
    return result


def evaluate_loader(model: nn.Module, loader: DataLoader, class_ids: list[str],
                    device: torch.device, thresholds: np.ndarray | float = 0.5) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    ys, scores, masks = [], [], []
    with torch.no_grad():
        for features, target, observed in loader:
            output = model(features.to(device))
            ys.append(target.numpy())
            scores.append(torch.sigmoid(output.clip_logits).cpu().numpy())
            masks.append(observed.numpy().astype(bool))
    if not ys:
        raise ValueError("Evaluation loader has no verified examples")
    y, p, mask = np.concatenate(ys), np.concatenate(scores), np.concatenate(masks)
    return multilabel_metrics(y, p, mask, class_ids, thresholds), y, p, mask


def run_verified_experiment(manifest: Path, class_ids: list[str], repo: Path,
                            output: Path, *, epochs: int = 1, batch_size: int = 4,
                            seed: int = 2026, device: str = "cpu",
                            resume: Path | None = None) -> dict[str, Any]:
    if epochs < 1 or batch_size < 1 or device not in {"cpu", "cuda"}:
        raise ValueError("Invalid training parameters")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    records = list(read_jsonl(manifest))
    audit = audit_records(records)
    train = VerifiedCropDataset(records, class_ids, repo, "train")
    validation = VerifiedCropDataset(records, class_ids, repo, "validation")
    if not len(train) or not len(validation):
        raise ValueError("Training and validation require verified exact-crop labels; weak tags alone are ineligible")
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    seed_all(seed)
    spec = ModelSpec("small_frame_cnn_v1", tuple(class_ids))
    model = SmallFrameCNN(spec).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(validation, batch_size=batch_size, shuffle=False, num_workers=0)
    curves = []
    start_epoch = 0
    if resume is not None:
        state = torch.load(resume, map_location=device, weights_only=True)
        if (state.get("checkpoint_type") != "phase2_verified_crop_research_only"
                or state.get("manifest_sha256") != manifest_hash
                or state.get("class_ids") != class_ids or state.get("seed") != seed
                or state.get("architecture") != spec.architecture):
            raise ValueError("Resume checkpoint does not match experiment identity")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start_epoch = int(state["completed_epochs"])
        curves = list(state["curves"])
        if start_epoch >= epochs:
            raise ValueError("Resume checkpoint has already completed requested epochs")
    output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, epochs):
        torch.manual_seed(seed + epoch + 1)  # repeatable epoch shuffle after resume
        model.train()
        losses = []
        for features, target, observed in train_loader:
            optimizer.zero_grad(set_to_none=True)
            output_batch = model(features.to(device))
            loss = masked_bce(output_batch.clip_logits, target.to(device), observed.to(device))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        validation_report, y, p, mask = evaluate_loader(model, validation_loader, class_ids, torch.device(device))
        curves.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)),
                       "validation_micro_f1_at_0_5": validation_report["micro_f1"]})
        thresholds = select_thresholds(y, p, mask)
        checkpoint = {"checkpoint_type": "phase2_verified_crop_research_only",
                      "architecture": spec.architecture, "class_ids": class_ids,
                      "sample_rate": spec.sample_rate, "n_mels": spec.n_mels,
                      "hop_length": spec.hop_length, "thresholds": thresholds.tolist(),
                      "state_dict": model.state_dict(),
                      "optimizer_state_dict": optimizer.state_dict(),
                      "manifest_sha256": manifest_hash, "seed": seed,
                      "completed_epochs": epoch + 1, "curves": curves,
                      "split_audit": audit}
        temporary = output.with_suffix(output.suffix + ".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(output)
    final_report = multilabel_metrics(y, p, mask, class_ids, thresholds)
    report = {"checkpoint": str(output), "manifest_sha256": manifest_hash,
              "class_ids": class_ids, "train_examples": len(train),
              "validation_examples": len(validation), "curves": curves,
              "thresholds": thresholds.tolist(), "validation": final_report,
              "split_audit": audit, "test_evaluated": False}
    output.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
