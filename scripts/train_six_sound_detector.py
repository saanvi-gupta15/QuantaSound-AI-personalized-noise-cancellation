"""Train an isolated six-sound CNN from random weights without altering the app.

This shares the canonical log-Mel input and only learns six output logits.
Existing 47-class predictions can therefore stay on the deployed checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

from scripts.train_focused_candidate import CachedFeatures, MANIFEST, TAXONOMY
from src.quantasound.dataset import load_manifest, load_taxonomy
from src.quantasound.model import QuantaSoundCNN


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/six_sound_detector"
CLASS_NAMES = ("Music", "Speech", "Computer keyboard", "Siren", "Train", "Cat")


class SixSoundDataset(Dataset):
    def __init__(self, source: CachedFeatures, indices: list[int]) -> None:
        self.source = source
        self.indices = indices
        self.records = source.records

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int):
        features, target, observed = self.source[index]
        return features, target[self.indices], observed[self.indices]


def predict(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    ys, ps, masks = [], [], []
    with torch.inference_mode():
        for features, target, observed in loader:
            ys.append(target.numpy()); masks.append(observed.numpy().astype(bool))
            ps.append(torch.sigmoid(model(features)).numpy())
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(masks)


def tune(y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> list[float]:
    values = []
    for index in range(y.shape[1]):
        known = mask[:, index]
        scores = []
        for threshold in np.arange(0.05, 0.951, 0.025):
            prediction = p[known, index] >= threshold
            precision, _, f1, _ = precision_recall_fscore_support(
                y[known, index], prediction, average="binary", zero_division=0)
            scores.append((float(f1) if precision >= 0.6 else -1.0, float(threshold)))
        best = max(scores, key=lambda item: (item[0], item[1]))
        values.append(best[1] if best[0] >= 0 else 0.95)
    return values


def metrics(y: np.ndarray, p: np.ndarray, mask: np.ndarray,
            thresholds: list[float]) -> dict:
    per_class = {}; flat_y = []; flat_pred = []; aps = []
    for index, name in enumerate(CLASS_NAMES):
        known = mask[:, index]
        if not known.any():
            per_class[name] = {"support": 0, "observed": 0,
                               "precision": None, "recall": None, "f1": None,
                               "average_precision": None,
                               "false_positives": None, "false_negatives": None}
            continue
        truth = y[known, index]
        scores = p[known, index]
        predicted = scores >= thresholds[index]
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predicted, average="binary", zero_division=0)
        ap = float(average_precision_score(truth, scores)) if truth.sum() else None
        if ap is not None:
            aps.append(ap)
        flat_y.extend(truth.tolist()); flat_pred.extend(predicted.tolist())
        per_class[name] = {"support": int(truth.sum()), "observed": int(known.sum()),
                           "precision": float(precision), "recall": float(recall),
                           "f1": float(f1), "average_precision": ap,
                           "false_positives": int(np.sum((truth == 0) & predicted)),
                           "false_negatives": int(np.sum((truth == 1) & (~predicted)))}
    return {"examples": int(y.shape[0]),
            "micro_f1": float(f1_score(flat_y, flat_pred, zero_division=0)),
            "mean_average_precision": float(np.mean(aps)) if aps else None,
            "per_class": per_class}


def run(epochs: int, seed: int, batch_size: int,
        dataset_weights: dict[str, float] | None = None,
        samples_per_epoch: int = 1200,
        checkpoint_filename: str = "six_sound_cnn.pt") -> dict:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    taxonomy = load_taxonomy(TAXONOMY)
    taxonomy_index = {row["display_name"]: index for index, row in enumerate(taxonomy)}
    indices = [taxonomy_index[name] for name in CLASS_NAMES]
    records = load_manifest(MANIFEST)
    manifest_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    data = {split: SixSoundDataset(CachedFeatures(records, taxonomy, split, manifest_hash), indices)
            for split in ("train", "validation", "test")}
    training = data["train"]
    # Balance the two source datasets, while keeping ESC-50 hard negatives.
    source_weights = dataset_weights or {"QuantaSoundTargetedMixture": 4.0,
                                         "FSD50K": 2.0}
    weights = [source_weights.get(row["dataset"], 1.0) for row in training.records]
    train_loader = DataLoader(training, batch_size=batch_size,
                              sampler=WeightedRandomSampler(weights, num_samples=samples_per_epoch,
                                                             replacement=True))
    validation_loader = DataLoader(data["validation"], batch_size=32)
    target = np.asarray(training.source.y[:, indices], dtype=np.float32)
    observed = np.asarray(training.source.mask[:, indices], dtype=np.float32)
    positive = (target * observed).sum(axis=0)
    negative = observed.sum(axis=0) - positive
    pos_weight = torch.tensor(np.clip(negative / np.maximum(positive, 1), 1, 4), dtype=torch.float32)
    model = QuantaSoundCNN(len(indices))
    optimizer = torch.optim.Adam(model.parameters(), lr=7e-4, weight_decay=1e-4)
    best = -1.0; best_state = None; best_optimizer = None; stale = 0; history = []
    resume = OUTPUT / "latest_training_state.pt"
    start_epoch = 1
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if (state["manifest_sha256"], state["seed"], state["batch_size"],
            state.get("source_weights", source_weights),
            state.get("samples_per_epoch", samples_per_epoch)) != (
                manifest_hash, seed, batch_size, source_weights, samples_per_epoch):
            raise ValueError("Stored run has different data or settings")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        best = state["best_score"]
        best_state = state["best_model_state_dict"]
        best_optimizer = state["best_optimizer_state_dict"]
        stale = state["stale_epochs"]
        history = state["history"]
        start_epoch = state["last_epoch"] + 1
        if stale >= 4:
            start_epoch = epochs + 1
        print(f"Resuming after epoch {state['last_epoch']}", flush=True)
    for epoch in range(start_epoch, epochs + 1):
        random.seed(seed + epoch); np.random.seed(seed + epoch); torch.manual_seed(seed + epoch)
        model.train(); losses = []
        for features, target, mask in train_loader:
            optimizer.zero_grad(set_to_none=True)
            terms = nn.functional.binary_cross_entropy_with_logits(
                model(features), target, pos_weight=pos_weight, reduction="none")
            loss = ((terms * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).mean()
            loss.backward(); optimizer.step()
            losses.append(float(loss.detach()))
        y, p, mask = predict(model, validation_loader)
        aps = [average_precision_score(y[mask[:, i], i], p[mask[:, i], i])
               for i in range(len(indices)) if y[mask[:, i], i].sum()]
        score = float(np.mean(aps))
        entry = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                 "validation_focus_map": score}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if score > best + 1e-4:
            best = score; stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_optimizer = copy.deepcopy(optimizer.state_dict())
        else:
            stale += 1
        temporary = resume.with_suffix(".tmp.pt")
        torch.save({"manifest_sha256": manifest_hash, "seed": seed, "batch_size": batch_size,
                    "last_epoch": epoch, "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_score": best, "best_model_state_dict": best_state,
                    "best_optimizer_state_dict": best_optimizer,
                    "stale_epochs": stale, "history": history,
                    "source_weights": source_weights,
                    "samples_per_epoch": samples_per_epoch}, temporary)
        temporary.replace(resume)
        if stale >= 4:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    y, p, mask = predict(model, validation_loader)
    thresholds = tune(y, p, mask)
    result = {"validation": metrics(y, p, mask, thresholds), "subsets": {},
              "thresholds": dict(zip(CLASS_NAMES, thresholds)),
              "history": history, "epochs_run": len(history),
              "best_validation_map": best, "random_initialization": True,
              "pretrained_weights": False, "deployed": False,
              "manifest_sha256": manifest_hash}
    result["dataset_weights"] = source_weights
    result["samples_per_epoch"] = samples_per_epoch
    for split in ("validation", "test"):
        dataset = data[split]
        result["subsets"][split] = {}
        for name, predicate in (("esc50", lambda row: row["dataset"] == "ESC-50"),
                                ("fsd50k", lambda row: row["dataset"] == "FSD50K"),
                                ("targeted_mixture", lambda row: row["dataset"] == "QuantaSoundTargetedMixture")):
            selected = [i for i, row in enumerate(dataset.records) if predicate(row)]
            if not selected:
                continue
            y, p, mask = predict(model, DataLoader(Subset(dataset, selected), batch_size=32))
            result["subsets"][split][name] = metrics(y, p, mask, thresholds)
    checkpoint = {"model_state_dict": best_state,
                  "optimizer_state_dict": best_optimizer,
                  "class_ids": [taxonomy[index]["class_id"] for index in indices],
                  "display_names": list(CLASS_NAMES), "thresholds": thresholds,
                  "feature_config": {"sample_rate": 16000, "duration_s": 4.0,
                                     "n_fft": 1024, "hop_length": 256, "n_mels": 128},
                  "seed": seed, "initialization": "random", "pretrained_weights": False,
                  "manifest_sha256": manifest_hash}
    path = OUTPUT / checkpoint_filename
    torch.save(checkpoint, path)
    result["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUTPUT / "training_report.json").write_text(json.dumps(result, indent=2) + "\n",
                                                   encoding="utf-8")
    return {"checkpoint": str(path), "epochs_run": len(history),
            "best_validation_map": best,
            "fsd50k_test": {key: value for key, value in result["subsets"]["test"]["fsd50k"].items()
                            if key != "per_class"},
            "esc50_test": {key: value for key, value in result["subsets"]["test"]["esc50"].items()
                           if key != "per_class"},
            "targeted_mixture_test": {key: value for key, value in
                                       result["subsets"]["test"].get("targeted_mixture", {}).items()
                                      if key != "per_class"}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2030)
    args = parser.parse_args()
    print(json.dumps(run(args.epochs, args.seed, args.batch_size), indent=2))


if __name__ == "__main__":
    main()
