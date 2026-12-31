"""Compare unchanged and mixture-fine-tuned focused checkpoints on one split.

This is a synthetic, weak-label diagnostic. The previously inspected original
test split cannot become a new untouched independent test by mixing its clips.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.quantasound.dataset import ManifestAudioDataset, load_manifest, load_taxonomy
from src.quantasound.inference import load_model
from src.quantasound.train import FeatureCacheDataset, evaluate


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/generated/ml_mixture_v1/combined_manifest.jsonl"
TAXONOMY = ROOT / "data/taxonomy/eleven_class_taxonomy_v1.csv"
BASELINE = ROOT / "models/experimental/eleven_class_cnn_validation_retuned.pt"
CANDIDATE = ROOT / "artifacts/ml_mixture_v1/finetune/quantasound_cnn.pt"
CACHE = ROOT / "artifacts/ml_mixture_v1/feature_cache"
OUTPUT = ROOT / "reports/ml_mixture_v1"


def compare(split: str, output: Path = OUTPUT, candidate: Path = CANDIDATE) -> dict:
    if split not in {"validation", "test"}:
        raise ValueError("Choose validation or test")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rows = load_manifest(MANIFEST)
    taxonomy = load_taxonomy(TAXONOMY)
    source = ManifestAudioDataset(rows, taxonomy, split, MANIFEST.parent)
    cache = FeatureCacheDataset(source, CACHE, split,
                                hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                                hashlib.sha256(TAXONOMY.read_bytes()).hexdigest())
    indices = {"isolated": [], "two_source": [], "three_source": []}
    for index, row in enumerate(source.records):
        name = "isolated" if not row.get("synthetic") else (
            "two_source" if len(row["mixture_sources"]) == 2 else "three_source")
        indices[name].append(index)
    output.mkdir(parents=True, exist_ok=True)
    result = {"split": split, "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
              "taxonomy_sha256": hashlib.sha256(TAXONOMY.read_bytes()).hexdigest(),
              "label_limit": "Weak source/crop tags; synthetic overlaps are not natural real-world mixtures. Original test sources have historical exposure.",
              "profiles": {}}
    details = []
    baseline_thresholds = torch.load(BASELINE, map_location="cpu", weights_only=True)["thresholds"]
    for name, path in (("active_focused", BASELINE),
                       ("mixture_finetune_frozen_thresholds", candidate),
                       ("mixture_finetune", candidate)):
        model, checkpoint, _, device = load_model(path, TAXONOMY, "cpu")
        used_thresholds = (baseline_thresholds if name == "mixture_finetune_frozen_thresholds"
                           else checkpoint["thresholds"])
        thresholds = torch.tensor(used_thresholds)
        profile = {"checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "parent_checkpoint_sha256": checkpoint.get("parent_checkpoint_sha256"),
                   "thresholds": dict(zip(checkpoint["class_ids"], used_thresholds)),
                   "subsets": {}}
        for category, selected in indices.items():
            loader = DataLoader(Subset(cache, selected), batch_size=16, shuffle=False)
            metrics = evaluate(model, loader, thresholds, device)
            metrics["fully_observed_rows"] = sum(bool(cache[index][2].all()) for index in selected)
            subset_details = []
            with torch.inference_mode():
                for start in range(0, len(selected), 16):
                    chosen = selected[start:start + 16]
                    batch = torch.stack([cache[index][0] for index in chosen])
                    probabilities = torch.sigmoid(model(batch)).numpy()
                    for index, scores in zip(chosen, probabilities):
                        row = source.records[index]
                        observed = set(row.get("observed_labels", checkpoint["class_ids"]))
                        tagged = set(row["labels"])
                        detected = {class_id for class_id, score, threshold in zip(
                            checkpoint["class_ids"], scores, used_thresholds)
                            if score >= threshold}
                        detail = {"profile": name, "split": split, "category": category,
                                        "recording_id": row["recording_id"],
                                        "source_recording_ids": row.get("mixture_sources", [row["recording_id"]]),
                                        "tagged_positive_class_ids": sorted(tagged),
                                        "observed_class_ids": sorted(observed),
                                        "detected_class_ids": sorted(detected),
                                        "missed_tagged_class_ids": sorted(tagged - detected),
                                        "additional_on_observed_negative_class_ids": sorted((detected & observed) - tagged),
                                        "scores_by_class_id": {class_id: float(score) for class_id, score in zip(
                                            checkpoint["class_ids"], scores)}}
                        details.append(detail)
                        subset_details.append(detail)
            metrics["all_tagged_classes_detected_count"] = sum(
                not row["missed_tagged_class_ids"] for row in subset_details)
            metrics["recordings_with_observed_negative_false_positive"] = sum(
                bool(row["additional_on_observed_negative_class_ids"]) for row in subset_details)
            profile["subsets"][category] = metrics
        result["profiles"][name] = profile
    (output / f"{split}_comparison.json").write_text(json.dumps(result, indent=2) + "\n",
                                                        encoding="utf-8")
    (output / f"{split}_prediction_details.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in details), encoding="utf-8")
    return {"split": split, "examples": {key: len(value) for key, value in indices.items()},
            "micro_f1": {profile: {kind: data["micro_f1"] for kind, data in item["subsets"].items()}
                         for profile, item in result["profiles"].items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--candidate", type=Path, default=CANDIDATE)
    arguments = parser.parse_args()
    print(json.dumps(compare(arguments.split, arguments.output, arguments.candidate), indent=2))
