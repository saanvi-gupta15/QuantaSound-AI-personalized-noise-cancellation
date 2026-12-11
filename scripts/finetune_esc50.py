"""Fine-tune QuantaSound's own ESC-50 checkpoint with light SpecAugment.

This keeps the existing grouped train/validation/test split. It does not use
external model weights. The existing checkpoint remains untouched unless the
validation-selected candidate provides a meaningful gain.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.quantasound.dataset import ManifestAudioDataset, load_manifest, load_taxonomy
from src.quantasound.inference import load_model
from src.quantasound.train import evaluate


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/esc50_experiment.jsonl"
TAXONOMY = ROOT / "data/taxonomy/quantasound_taxonomy.csv"
SOURCE = ROOT / "models/esc50_custom_cnn.pt"
OUTPUT = ROOT / "artifacts/esc50_specaugment_finetune"
SEED = 2026


def cache_split(records: list[dict], taxonomy: list[dict], split: str) -> TensorDataset:
    dataset = ManifestAudioDataset(records, taxonomy, split, MANIFEST.parent)
    features, targets, masks = [], [], []
    for index in range(len(dataset)):
        feature, target, mask = dataset[index]
        features.append(feature); targets.append(target); masks.append(mask)
    return TensorDataset(torch.stack(features), torch.stack(targets), torch.stack(masks))


def specaugment(features: torch.Tensor) -> torch.Tensor:
    features = features.clone()
    for index in range(len(features)):
        replacement = features[index].mean()
        if torch.rand(()) < 0.6:
            width = int(torch.randint(1, 13, ()).item())
            start = int(torch.randint(0, features.shape[2] - width + 1, ()).item())
            features[index, :, start:start + width, :] = replacement
        if torch.rand(()) < 0.6:
            width = int(torch.randint(1, 31, ()).item())
            start = int(torch.randint(0, features.shape[3] - width + 1, ()).item())
            features[index, :, :, start:start + width] = replacement
    return features


def validation_predictions(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    targets, scores, masks = [], [], []
    model.eval()
    with torch.inference_mode():
        for features, target, mask in loader:
            targets.append(target.numpy())
            scores.append(torch.sigmoid(model(features)).numpy())
            masks.append(mask.numpy().astype(bool))
    return np.concatenate(targets), np.concatenate(scores), np.concatenate(masks)


def tune_thresholds(y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> torch.Tensor:
    grid = np.arange(0.1, 0.91, 0.05)
    thresholds = []
    for j in range(y.shape[1]):
        known = mask[:, j]
        if not known.any() or y[known, j].sum() == 0:
            thresholds.append(0.5)
            continue
        scores = [f1_score(y[known, j], p[known, j] >= value, zero_division=0) for value in grid]
        thresholds.append(float(grid[int(np.argmax(scores))]))
    return torch.tensor(thresholds)


def main() -> None:
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    records = load_manifest(MANIFEST)
    taxonomy = load_taxonomy(TAXONOMY)
    model, old_checkpoint, _, _ = load_model(SOURCE, TAXONOMY, "cpu")
    train_data = cache_split(records, taxonomy, "train")
    validation_data = cache_split(records, taxonomy, "validation")
    test_data = cache_split(records, taxonomy, "test")
    train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
    val_loader = DataLoader(validation_data, batch_size=16)
    test_loader = DataLoader(test_data, batch_size=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    baseline_val = evaluate(model, val_loader, torch.tensor(old_checkpoint["thresholds"]), torch.device("cpu"))
    best_state = None; best_optimizer = None; best_thresholds = None
    best_val_f1 = baseline_val["micro_f1"]
    history = []
    for epoch in range(1, 9):
        model.train(); losses = []
        for features, targets, observed in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(specaugment(features))
            loss_terms = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            loss = (loss_terms * observed).sum() / observed.sum().clamp_min(1)
            loss.backward(); optimizer.step()
            losses.append(float(loss.detach()))
        y, p, mask = validation_predictions(model, val_loader)
        thresholds = tune_thresholds(y, p, mask)
        val = evaluate(model, val_loader, thresholds, torch.device("cpu"))
        entry = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                 "validation_micro_f1": val["micro_f1"],
                 "validation_mAP": val["mean_average_precision"]}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if val["micro_f1"] > best_val_f1:
            best_val_f1 = val["micro_f1"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_optimizer = copy.deepcopy(optimizer.state_dict())
            best_thresholds = thresholds.tolist()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = {"protocol": "Same source-group split; fine-tune team-trained checkpoint for 8 epochs, choose epoch by validation micro F1.",
              "exploratory_warning": "Test split has previously been inspected during model development; results are not a fresh blind benchmark.",
              "source_checkpoint_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "seed": SEED, "learning_rate": 1e-4, "weight_decay": 1e-4,
              "augmentation": "Per-sample frequency and time masking on log-Mel features (each with probability 0.6).",
              "baseline_validation_micro_f1": baseline_val["micro_f1"],
              "history": history, "candidate_saved": best_state is not None}
    if best_state is not None:
        model.load_state_dict(best_state)
        val = evaluate(model, val_loader, torch.tensor(best_thresholds), torch.device("cpu"))
        test = evaluate(model, test_loader, torch.tensor(best_thresholds), torch.device("cpu"))
        report["selected_validation"] = {k: val[k] for k in ("micro_f1", "macro_f1", "mean_average_precision")}
        report["selected_test"] = {k: test[k] for k in ("micro_f1", "macro_f1", "mean_average_precision")}
        candidate = dict(old_checkpoint)
        candidate.update({"model_state_dict": best_state, "optimizer_state_dict": best_optimizer,
                          "thresholds": best_thresholds, "fine_tune_seed": SEED,
                          "fine_tune_from_team_checkpoint": True,
                          "pretrained_weights": False})
        torch.save(candidate, OUTPUT / "quantasound_cnn.pt")
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
