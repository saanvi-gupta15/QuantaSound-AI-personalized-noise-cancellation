"""Retune a trained candidate's thresholds on validation only, without retraining."""
from __future__ import annotations

import argparse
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--cache-dir", type=Path, default=ARTIFACTS / "feature_cache")
    parser.add_argument("--skip-test-evaluation", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, checkpoint, taxonomy, device = load_model(args.checkpoint, TAXONOMY, "cpu")
    records = load_manifest(args.manifest)
    manifest_digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    taxonomy_digest = hashlib.sha256(TAXONOMY.read_bytes()).hexdigest()
    loaders = {}
    for split in (("validation",) if args.skip_test_evaluation else ("validation", "test")):
        source = ManifestAudioDataset(records, load_taxonomy(TAXONOMY), split, args.manifest.parent)
        cached = FeatureCacheDataset(source, args.cache_dir, split,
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
    raw = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    raw["thresholds"] = thresholds
    raw["threshold_selection"] = "per-class isolated validation F1 on expanded grid; exploratory"
    raw["threshold_grid"] = GRID.tolist()
    raw["threshold_parent_checkpoint_sha256"] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(raw, args.output)
    tuned = torch.tensor(thresholds)
    report = {
        "decision_scope": "Exploratory threshold revision. The initial test report was inspected before this revision; another independent test is required for an unbiased release estimate.",
        "weights_changed": False,
        "parent_checkpoint_sha256": raw["threshold_parent_checkpoint_sha256"],
        "checkpoint_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "thresholds_by_class": {row["display_name"]: value for row, value in zip(taxonomy, thresholds)},
        "validation": evaluate(model, loaders["validation"], tuned, device),
    }
    if not args.skip_test_evaluation:
        report["test_exploratory"] = evaluate(model, loaders["test"], tuned, device)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"checkpoint": str(args.output),
                      "validation_micro_f1": report["validation"]["micro_f1"],
                      "test_micro_f1_exploratory": report.get("test_exploratory", {}).get("micro_f1")}, indent=2))


if __name__ == "__main__":
    main()
