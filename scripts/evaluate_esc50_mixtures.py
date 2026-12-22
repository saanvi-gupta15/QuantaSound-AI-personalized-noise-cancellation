"""Evaluate the deployed CNN on held-out synthetic ESC-50 mixtures."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.quantasound.dataset import ManifestAudioDataset, load_manifest
from src.quantasound.inference import load_model
from src.quantasound.train import evaluate


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/manifests/esc50_source_recordings.jsonl"
MIXTURES = ROOT / "data/generated/esc50_group_stratified/mixtures.jsonl"
CHECKPOINT = ROOT / "models/esc50_custom_cnn.pt"
TAXONOMY = ROOT / "data/taxonomy/quantasound_taxonomy.csv"
REPORT = ROOT / "reports/esc50/heldout_mixture_metrics_by_source_count.json"


def main() -> None:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    sources = load_manifest(SOURCE)
    mixtures = load_manifest(MIXTURES)
    source_splits = {row["recording_id"]: row["split"] for row in sources}
    source_groups = {row["recording_id"]: row["group_id"] for row in sources}
    for mixture in mixtures:
        if not mixture.get("synthetic") or not mixture.get("mixture_stem_uris"):
            raise ValueError("Mixture is missing synthetic provenance or stems")
        if any(source_splits.get(source_id) != mixture["split"]
               for source_id in mixture["mixture_sources"]):
            raise ValueError(f"Cross-split mixture source: {mixture['recording_id']}")
    model, checkpoint, taxonomy, _ = load_model(CHECKPOINT, TAXONOMY, "cpu")
    thresholds = torch.tensor(checkpoint["thresholds"])
    output = {}
    for split in ("validation", "test"):
        dataset = ManifestAudioDataset(mixtures, taxonomy, split, MIXTURES.parent)
        if not dataset:
            raise ValueError(f"No {split} mixtures")
        metrics = evaluate(model, DataLoader(dataset, batch_size=16),
                           thresholds, torch.device("cpu"))
        label_counts = Counter(len(row["labels"]) for row in dataset.records)
        by_source_count = {}
        for source_count in sorted({len(row["mixture_sources"]) for row in dataset.records}):
            subset_rows = [row for row in dataset.records if len(row["mixture_sources"]) == source_count]
            subset = ManifestAudioDataset(subset_rows, taxonomy, split, MIXTURES.parent)
            subgroup = evaluate(model, DataLoader(subset, batch_size=16),
                                thresholds, torch.device("cpu"))
            by_source_count[str(source_count)] = {
                "examples": len(subset), "micro_f1": subgroup["micro_f1"],
                "macro_f1": subgroup["macro_f1"],
                "mean_average_precision": subgroup["mean_average_precision"],
                "hamming_loss": subgroup["hamming_loss"],
                "per_trained_class": [dict(row, class_id=taxonomy[index]["class_id"],
                                           display_name=taxonomy[index]["display_name"])
                                      for index, row in enumerate(subgroup["per_class"])
                                      if row["support"] > 0],
            }
        output[split] = {
            "by_source_count": by_source_count,
            "examples": len(dataset),
            "distinct_source_groups": len({source_groups[source_id]
                                           for row in dataset.records
                                           for source_id in row["mixture_sources"]}),
            "positive_label_count_distribution": dict(sorted(label_counts.items())),
            "micro_f1": metrics["micro_f1"],
            "macro_f1": metrics["macro_f1"],
            "mean_average_precision": metrics["mean_average_precision"],
            "hamming_loss": metrics["hamming_loss"],
            "per_trained_class": [dict(row, class_id=taxonomy[index]["class_id"],
                                       display_name=taxonomy[index]["display_name"])
                                  for index, row in enumerate(metrics["per_class"])
                                  if row["support"] > 0],
        }
        print(json.dumps({"split": split, "examples": len(dataset),
                          "micro_f1": metrics["micro_f1"],
                          "mean_average_precision": metrics["mean_average_precision"]}), flush=True)
    report = {
        "protocol": "Evaluate the deployed seed-42 checkpoint and its saved validation thresholds on synthetic mixtures from source-group validation/test splits. No mixture is used for selection or retraining.",
        "analysis_status": "Post-hoc descriptive stratification of a previously inspected synthetic test; not a new unbiased model-selection result",
        "limitations": "Mixtures have known stems but reuse held-out source clips. These scores measure synthetic overlap, not naturally overlapping soundscapes or source-separation/ANC performance.",
        "checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "mixture_manifest_sha256": hashlib.sha256(MIXTURES.read_bytes()).hexdigest(),
        "results": output,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(REPORT)}))


if __name__ == "__main__":
    main()
