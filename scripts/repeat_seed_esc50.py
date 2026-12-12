"""Run two additional from-scratch ESC-50 CNN seeds on cached features.

All runs use the same grouped split, model, loss and training settings as the
original seed-42 experiment. Outputs are research comparisons; this script
never replaces the deployed checkpoint.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.quantasound.dataset import ManifestAudioDataset, load_manifest, load_taxonomy
from src.quantasound.model import QuantaSoundCNN
from src.quantasound.train import evaluate, seed_everything


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/esc50_experiment.jsonl"
TAXONOMY = ROOT / "data/taxonomy/quantasound_taxonomy.csv"
OUTPUT = ROOT / "artifacts/esc50_repeated_seeds"
REPORT = ROOT / "reports/esc50/repeated_seed_metrics.json"
SEEDS = (43, 44)


def cached_dataset(records: list[dict], taxonomy: list[dict], split: str) -> TensorDataset:
    source = ManifestAudioDataset(records, taxonomy, split, MANIFEST.parent)
    features, targets, masks = [], [], []
    for index in range(len(source)):
        feature, target, mask = source[index]
        features.append(feature); targets.append(target); masks.append(mask)
    return TensorDataset(torch.stack(features), torch.stack(targets), torch.stack(masks))


def thresholds_on_validation(model: nn.Module, loader: DataLoader) -> torch.Tensor:
    truth, scores, masks = [], [], []
    model.eval()
    with torch.inference_mode():
        for features, targets, observed in loader:
            truth.append(targets.numpy())
            scores.append(torch.sigmoid(model(features)).numpy())
            masks.append(observed.numpy().astype(bool))
    y, p, mask = np.concatenate(truth), np.concatenate(scores), np.concatenate(masks)
    grid = np.arange(0.1, 0.91, 0.05)
    chosen = []
    for j in range(y.shape[1]):
        known = mask[:, j]
        if not known.any() or y[known, j].sum() == 0:
            chosen.append(0.5)
        else:
            values = [f1_score(y[known, j], p[known, j] >= threshold, zero_division=0)
                      for threshold in grid]
            chosen.append(float(grid[int(np.argmax(values))]))
    return torch.tensor(chosen)


def run_seed(seed: int, data: dict[str, TensorDataset], taxonomy: list[dict],
             trained_indices: np.ndarray) -> dict:
    seed_everything(seed)
    model = QuantaSoundCNN(len(taxonomy))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    train_loader = DataLoader(data["train"], batch_size=16, shuffle=True)
    val_loader = DataLoader(data["validation"], batch_size=16)
    test_loader = DataLoader(data["test"], batch_size=16)
    best_loss = float("inf"); best_state = None; best_optimizer = None
    history = []; stale = 0
    for epoch in range(1, 13):
        model.train(); losses = []
        for features, targets, observed in train_loader:
            optimizer.zero_grad(set_to_none=True)
            terms = nn.functional.binary_cross_entropy_with_logits(model(features), targets,
                                                                  reduction="none")
            loss = (terms * observed).sum() / observed.sum().clamp_min(1)
            loss.backward(); optimizer.step()
            losses.append(float(loss.detach()))
        model.eval(); validation_losses = []
        with torch.inference_mode():
            for features, targets, observed in val_loader:
                terms = nn.functional.binary_cross_entropy_with_logits(model(features), targets,
                                                                      reduction="none")
                validation_losses.append(float((terms * observed).sum() /
                                               observed.sum().clamp_min(1)))
        val_loss = float(np.mean(validation_losses))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "validation_loss": val_loss})
        print(json.dumps({"seed": seed, **history[-1]}), flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            best_optimizer = copy.deepcopy(optimizer.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= 5:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    thresholds = thresholds_on_validation(model, val_loader)
    val = evaluate(model, val_loader, thresholds, torch.device("cpu"))
    test = evaluate(model, test_loader, thresholds, torch.device("cpu"))
    top1_correct = 0; total = 0
    with torch.inference_mode():
        for features, targets, _ in test_loader:
            scores = model(features).numpy()[:, trained_indices]
            truth = targets.numpy()[:, trained_indices].argmax(axis=1)
            top1_correct += int(np.sum(scores.argmax(axis=1) == truth))
            total += len(truth)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": best_state,
                "optimizer_state_dict": best_optimizer,
                "class_ids": [row["class_id"] for row in taxonomy],
                "thresholds": thresholds.tolist(), "seed": seed,
                "initialization": "random", "pretrained_weights": False},
               OUTPUT / f"seed_{seed}.pt")
    return {"seed": seed, "epochs_run": len(history), "best_validation_loss": best_loss,
            "validation_micro_f1": val["micro_f1"],
            "validation_mAP": val["mean_average_precision"],
            "test_micro_f1": test["micro_f1"],
            "test_macro_f1": test["macro_f1"],
            "test_mAP": test["mean_average_precision"],
            "test_top1_correct": top1_correct, "test_top1_accuracy": top1_correct / total,
            "test_examples": total,
            "trained_per_class": [{"class_id": taxonomy[j]["class_id"],
                                   "display_name": taxonomy[j]["display_name"],
                                   "support": test["per_class"][j]["support"],
                                   "f1": test["per_class"][j]["f1"],
                                   "average_precision": test["per_class"][j]["average_precision"]}
                                  for j in trained_indices],
            "history": history}


def main() -> None:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    taxonomy = load_taxonomy(TAXONOMY)
    records = load_manifest(MANIFEST)
    class_ids = [row["class_id"] for row in taxonomy]
    trained_ids = sorted({label for row in records if row["split"] == "train"
                          for label in row["labels"]})
    trained_indices = np.asarray([class_ids.index(class_id) for class_id in trained_ids])
    data = {split: cached_dataset(records, taxonomy, split)
            for split in ("train", "validation", "test")}
    original = json.loads((ROOT / "reports/esc50/cnn_metrics.json").read_text())
    baseline = {"seed": 42, "test_micro_f1": original["test_metrics"]["micro_f1"],
                "test_macro_f1": original["test_metrics"]["macro_f1"],
                "test_mAP": original["test_metrics"]["mean_average_precision"],
                "test_top1_accuracy": 194 / 383}
    additional = [run_seed(seed, data, taxonomy, trained_indices) for seed in SEEDS]
    results = [baseline] + additional
    report = {"protocol": "Three random initialization seeds on the same grouped ESC-50 split; 12-epoch maximum, validation-loss checkpoint, validation-tuned per-class thresholds.",
              "warning": "Test set had been inspected previously. Seed range is descriptive, not an unbiased confidence interval or official ESC-50 five-fold benchmark.",
              "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
              "deployed_checkpoint_unchanged": True,
              "seeds": results,
              "aggregate": {metric: {"mean": float(np.mean([row[metric] for row in results])),
                                     "min": float(np.min([row[metric] for row in results])),
                                     "max": float(np.max([row[metric] for row in results]))}
                            for metric in ("test_micro_f1", "test_macro_f1", "test_mAP",
                                           "test_top1_accuracy")}}
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"aggregate": report["aggregate"], "report": str(REPORT)}, indent=2))


if __name__ == "__main__":
    main()
