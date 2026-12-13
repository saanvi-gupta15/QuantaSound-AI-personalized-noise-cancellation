"""Train a new QuantaSound CNN from random weights on ESC-50 plus focused FSD50K.

The model is saved only under ignored artifacts/. It cannot replace the
deployed checkpoint until isolated, mixed, and external checks are reviewed.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

from src.quantasound.dataset import ManifestAudioDataset, load_manifest, load_taxonomy
from src.quantasound.model import QuantaSoundCNN
from src.quantasound.train import evaluate


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/focused_experiment.jsonl"
TAXONOMY = ROOT / "data/taxonomy/quantasound_taxonomy.csv"
OUTPUT = ROOT / "artifacts/focused_candidate"
FOCUS_NAMES = {"Music", "Speech", "Computer keyboard", "Siren", "Train", "Cat"}


class CachedFeatures(Dataset):
    def __init__(self, records: list[dict], taxonomy: list[dict], split: str,
                 manifest_digest: str) -> None:
        self.source = ManifestAudioDataset(records, taxonomy, split, MANIFEST.parent)
        self.records = self.source.records
        root = OUTPUT / "feature_cache"
        root.mkdir(parents=True, exist_ok=True)
        self.meta_path = root / f"{split}.json"
        self.paths = {name: root / f"{split}_{name}.dat" for name in ("x", "y", "mask")}
        identity = {"manifest_sha256": manifest_digest,
                    "taxonomy_sha256": hashlib.sha256(TAXONOMY.read_bytes()).hexdigest(),
                    "split": split, "examples": len(self.source)}
        existing = json.loads(self.meta_path.read_text(encoding="utf-8")) if self.meta_path.is_file() else {}
        if not all(existing.get(key) == value for key, value in identity.items()) or not all(
                path.is_file() for path in self.paths.values()):
            first_x, _, _ = self.source[0]
            shape = [len(self.source), *first_x.shape]
            x = np.memmap(self.paths["x"], dtype=np.float16, mode="w+", shape=tuple(shape))
            y = np.memmap(self.paths["y"], dtype=np.uint8, mode="w+",
                          shape=(len(self.source), len(taxonomy)))
            mask = np.memmap(self.paths["mask"], dtype=np.uint8, mode="w+",
                             shape=(len(self.source), len(taxonomy)))
            for index in range(len(self.source)):
                features, target, observed = self.source[index]
                x[index] = features.numpy().astype(np.float16)
                y[index] = target.numpy().astype(np.uint8)
                mask[index] = observed.numpy().astype(np.uint8)
                if (index + 1) % 250 == 0:
                    print(f"Cached {split}: {index + 1}/{len(self.source)}", flush=True)
            x.flush(); y.flush(); mask.flush()
            identity["feature_shape"] = shape
            self.meta_path.write_text(json.dumps(identity, indent=2), encoding="utf-8")
            existing = identity
        self.shape = tuple(existing["feature_shape"])
        self.x = np.memmap(self.paths["x"], dtype=np.float16, mode="r", shape=self.shape)
        self.y = np.memmap(self.paths["y"], dtype=np.uint8, mode="r",
                           shape=(len(self.source), len(taxonomy)))
        self.mask = np.memmap(self.paths["mask"], dtype=np.uint8, mode="r",
                              shape=(len(self.source), len(taxonomy)))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        return (torch.from_numpy(np.asarray(self.x[index], dtype=np.float32)),
                torch.from_numpy(np.asarray(self.y[index], dtype=np.float32)),
                torch.from_numpy(np.asarray(self.mask[index], dtype=np.float32)))


def probabilities(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    ys, ps, masks = [], [], []
    with torch.inference_mode():
        for x, y, mask in loader:
            ys.append(y.numpy()); masks.append(mask.numpy().astype(bool))
            ps.append(torch.sigmoid(model(x)).numpy())
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(masks)


def tune_thresholds(y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> list[float]:
    grid = np.arange(0.05, 0.951, 0.025)
    values = []
    for index in range(y.shape[1]):
        known = mask[:, index]
        if not known.any() or y[known, index].sum() == 0:
            values.append(0.5)
            continue
        f1 = [f1_score(y[known, index], p[known, index] >= threshold,
                       zero_division=0) for threshold in grid]
        values.append(float(grid[int(np.argmax(f1))]))
    return values


def mean_ap(y: np.ndarray, p: np.ndarray, mask: np.ndarray,
            target_indices: set[int]) -> float:
    scores = []
    for index in target_indices:
        known = mask[:, index]
        if known.any() and y[known, index].sum() and y[known, index].sum() < known.sum():
            scores.append(average_precision_score(y[known, index], p[known, index]))
    return float(np.mean(scores)) if scores else 0.0


def evaluate_subset(model: nn.Module, dataset: CachedFeatures, indices: list[int],
                    thresholds: list[float]) -> dict:
    loader = DataLoader(Subset(dataset, indices), batch_size=32)
    y, p, mask = probabilities(model, loader)
    pred = p >= np.asarray(thresholds)
    metrics = evaluate(model, loader, torch.tensor(thresholds), torch.device("cpu"))
    known_rows = np.flatnonzero(mask.sum(axis=1) > 0)
    trained = np.flatnonzero(mask.any(axis=0))
    single_label = len(known_rows) and np.all(y[np.ix_(known_rows, trained)].sum(axis=1) == 1)
    top1 = float(np.mean(np.argmax(p[np.ix_(known_rows, trained)], axis=1) ==
                         np.argmax(y[np.ix_(known_rows, trained)], axis=1))) if single_label else None
    return {"examples": len(indices), "micro_f1": metrics["micro_f1"],
            "macro_f1": metrics["macro_f1"],
            "mean_average_precision": metrics["mean_average_precision"],
            "top1": top1, "per_class": metrics["per_class"]}


def run(epochs: int, batch_size: int, seed: int) -> dict:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = load_manifest(MANIFEST)
    taxonomy = load_taxonomy(TAXONOMY)
    digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    data = {split: CachedFeatures(records, taxonomy, split, digest)
            for split in ("train", "validation", "test")}
    train = data["train"]
    sample_weights = [3.0 if row["dataset"] == "FSD50K" else
                      2.0 if row["dataset"] == "QuantaSoundSyntheticMixtures" and
                      any(value in row["labels"] for value in
                          ("/m/04rlf", "/m/09x0r", "/m/01m2v", "/m/03kmc9", "/m/07jdr"))
                      else 1.0 for row in train.records]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train), replacement=True)
    train_loader = DataLoader(train, batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(data["validation"], batch_size=32)
    target = np.asarray(train.y, dtype=np.float32)
    observed = np.asarray(train.mask, dtype=np.float32)
    positive = (target * observed).sum(axis=0)
    negative = observed.sum(axis=0) - positive
    pos_weight = torch.tensor(np.clip(negative / np.maximum(positive, 1), 1, 8), dtype=torch.float32)
    model = QuantaSoundCNN(len(taxonomy))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    focus_indices = {index for index, row in enumerate(taxonomy)
                     if row["display_name"] in FOCUS_NAMES}
    all_indices = {index for index in range(len(taxonomy)) if positive[index] > 0}
    best = -1.0; best_state = None; best_optimizer = None
    history = []; stale = 0
    resume_path = OUTPUT / "latest_training_state.pt"
    start_epoch = 1
    if resume_path.is_file():
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        if state["manifest_sha256"] != digest or state["seed"] != seed or state["batch_size"] != batch_size:
            raise ValueError("Stored training state has different data or run settings")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        best = state["best_score"]
        best_state = state["best_model_state_dict"]
        best_optimizer = state["best_optimizer_state_dict"]
        history = state["history"]
        stale = state["stale_epochs"]
        start_epoch = state["last_epoch"] + 1
        if stale >= 4:
            start_epoch = epochs + 1
        print(f"Resuming after epoch {state['last_epoch']}", flush=True)
    for epoch in range(start_epoch, epochs + 1):
        random.seed(seed + epoch); np.random.seed(seed + epoch); torch.manual_seed(seed + epoch)
        model.train(); losses = []
        for x, y, mask in train_loader:
            optimizer.zero_grad(set_to_none=True)
            terms = nn.functional.binary_cross_entropy_with_logits(
                model(x), y, reduction="none", pos_weight=pos_weight)
            loss = ((terms * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).mean()
            loss.backward(); optimizer.step()
            losses.append(float(loss.detach()))
        y, p, mask = probabilities(model, val_loader)
        focus_ap = mean_ap(y, p, mask, focus_indices)
        all_ap = mean_ap(y, p, mask, all_indices)
        objective = 0.5 * focus_ap + 0.5 * all_ap
        entry = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                 "validation_focus_map": focus_ap, "validation_all_map": all_ap,
                 "selection_score": objective}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        (OUTPUT / "epoch_progress.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if objective > best + 1e-4:
            best = objective; stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_optimizer = copy.deepcopy(optimizer.state_dict())
        else:
            stale += 1
        temporary_state = resume_path.with_suffix(".tmp.pt")
        torch.save({"manifest_sha256": digest, "seed": seed, "batch_size": batch_size,
                    "last_epoch": epoch, "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_score": best, "best_model_state_dict": best_state,
                    "best_optimizer_state_dict": best_optimizer,
                    "history": history, "stale_epochs": stale}, temporary_state)
        temporary_state.replace(resume_path)
        if stale >= 4:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    y, p, mask = probabilities(model, val_loader)
    thresholds = tune_thresholds(y, p, mask)
    all_val = evaluate(model, val_loader, torch.tensor(thresholds), torch.device("cpu"))
    test_loader = DataLoader(data["test"], batch_size=32)
    all_test = evaluate(model, test_loader, torch.tensor(thresholds), torch.device("cpu"))
    splits = {}
    for name in ("validation", "test"):
        source = data[name]
        splits[name] = {}
        for subset_name, predicate in (
                ("esc50_isolated", lambda row: row["dataset"] == "ESC-50"),
                ("fsd50k_isolated", lambda row: row["dataset"] == "FSD50K")):
            indices = [i for i, row in enumerate(source.records) if predicate(row)]
            splits[name][subset_name] = evaluate_subset(model, source, indices, thresholds)
    trained_ids = sorted({label for row in train.records for label in row["labels"]})
    checkpoint = {"model_state_dict": best_state, "optimizer_state_dict": best_optimizer,
                  "num_classes": len(taxonomy), "class_ids": [row["class_id"] for row in taxonomy],
                  "trained_class_ids": trained_ids,
                  "display_names": [row["display_name"] for row in taxonomy],
                  "thresholds": thresholds,
                  "feature_config": {"sample_rate": 16000, "duration_s": 4.0,
                                     "n_fft": 1024, "hop_length": 256, "n_mels": 128},
                  "seed": seed, "initialization": "random", "pretrained_weights": False,
                  "training_manifest_sha256": digest,
                  "training_method": "per-example masked BCE, capped positive weight, balanced source sampling"}
    candidate_path = OUTPUT / "quantasound_cnn.pt"
    torch.save(checkpoint, candidate_path)
    report = {"candidate_sha256": hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
              "candidate_deployed": False, "random_initialization": True,
              "pretrained_weights": False,
              "selection": "Highest equal-weighted validation focus-class and all-observed-class mAP; no test set used for selection.",
              "manifest_sha256": digest, "seed": seed, "batch_size": batch_size,
              "max_epochs": epochs, "epochs_run": len(history), "history": history,
              "positive_class_counts": {row["display_name"]: int(positive[index])
                                        for index, row in enumerate(taxonomy) if positive[index] > 0},
              "trained_classes": len(trained_ids),
              "validation": {name: all_val[name] for name in
                             ("micro_f1", "macro_f1", "mean_average_precision")},
              "test": {name: all_test[name] for name in
                       ("micro_f1", "macro_f1", "mean_average_precision")},
              "subsets": splits,
              "limitations": "FSD50K selection is small and weakly labeled; this is not a full FSD50K or ESC-50 benchmark. The ESC-50 test set was inspected before this experiment. External user samples remain diagnostic only."}
    (OUTPUT / "training_report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                   encoding="utf-8")
    return {"candidate": str(candidate_path), "trained_classes": len(trained_ids),
            "epochs_run": len(history), "validation": report["validation"],
            "test": report["test"],
            "esc50_test": {key: value for key, value in splits["test"]["esc50_isolated"].items()
                           if key != "per_class"},
            "fsd50k_test": {key: value for key, value in splits["test"]["fsd50k_isolated"].items()
                            if key != "per_class"}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    print(json.dumps(run(args.epochs, args.batch_size, args.seed), indent=2))


if __name__ == "__main__":
    main()
