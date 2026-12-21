"""Retune a trained candidate's thresholds on validation only, without retraining."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.quantasound.dataset import ManifestAudioDataset, load_manifest, load_taxonomy
from src.quantasound.inference import load_model
from src.quantasound.train import FeatureCacheDataset, evaluate


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/eleven_class_uploader_grouped_v1.jsonl"
TAXONOMY = ROOT / "data/taxonomy/eleven_class_taxonomy_v1.csv"
ARTIFACTS = ROOT / "artifacts/eleven_class_uploader_grouped_v1"
INPUT = ARTIFACTS / "quantasound_cnn.pt"
OUTPUT = ARTIFACTS / "quantasound_cnn_validation_retuned.pt"
REPORT = ARTIFACTS / "validation_retuning_report.json"
GRID = np.r_[np.arange(.05, .951, .025), .975, .99, .995, .999]


def main() -> None:
    torch.set_num_threads(4)
    model, checkpoint, taxonomy, device = load_model(INPUT, TAXONOMY, "cpu")
    records = load_manifest(MANIFEST)
    manifest_digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    taxonomy_digest = hashlib.sha256(TAXONOMY.read_bytes()).hexdigest()
    loaders = {}
    for split in ("validation", "test"):
        source = ManifestAudioDataset(records, load_taxonomy(TAXONOMY), split, MANIFEST.parent)
        cached = FeatureCacheDataset(source, ARTIFACTS / "feature_cache", split,
                                     manifest_digest, taxonomy_digest)
        loaders[split] = DataLoader(cached, batch_size=32)
    truths, scores, masks = [], [], []
    with torch.inference_mode():
        for features, targets, observed in loaders["validation"]:
            truths.append(targets.numpy())
            scores.append(torch.sigmoid(model(features)).numpy())
            masks.append(observed.numpy().astype(bool))
    y, p, mask = (np.concatenate(items) for items in (truths, scores, masks))
    thresholds = []
    for index in range(y.shape[1]):
        known = mask[:, index]
        if not known.any() or y[known, index].sum() == 0:
            thresholds.append(.5)
            continue
        values = [f1_score(y[known, index], p[known, index] >= value,
                           zero_division=0) for value in GRID]
        thresholds.append(float(GRID[int(np.argmax(values))]))
    raw = torch.load(INPUT, map_location="cpu", weights_only=True)
    raw["thresholds"] = thresholds
    raw["threshold_selection"] = "per-class validation F1 on expanded grid; exploratory after initial test inspection"
    raw["threshold_grid"] = GRID.tolist()
    raw["parent_checkpoint_sha256"] = hashlib.sha256(INPUT.read_bytes()).hexdigest()
    torch.save(raw, OUTPUT)
    tuned = torch.tensor(thresholds)
    report = {
        "decision_scope": "Exploratory threshold revision. The initial test report was inspected before this revision; another independent test is required for an unbiased release estimate.",
        "weights_changed": False,
        "parent_checkpoint_sha256": raw["parent_checkpoint_sha256"],
        "checkpoint_sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
        "thresholds_by_class": {row["display_name"]: value for row, value in zip(taxonomy, thresholds)},
        "validation": evaluate(model, loaders["validation"], tuned, device),
        "test_exploratory": evaluate(model, loaders["test"], tuned, device),
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"checkpoint": str(OUTPUT),
                      "validation_micro_f1": report["validation"]["micro_f1"],
                      "test_micro_f1_exploratory": report["test_exploratory"]["micro_f1"],
                      "test_map_exploratory": report["test_exploratory"]["mean_average_precision"]}, indent=2))


if __name__ == "__main__":
    main()
