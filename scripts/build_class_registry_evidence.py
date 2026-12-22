"""Build a per-class evidence registry from local, versioned experiment manifests.

The output records candidate label provenance. It never promotes weak labels to
verified crop truth or merges splits from distinct experiments.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TAXONOMY = ROOT / "data/taxonomy/quantasound_taxonomy.csv"
EXPERIMENTS = {
    "esc50_source_group_v1": (
        ROOT / "data/manifests/esc50_experiment.jsonl",
        ROOT / "models/esc50_custom_cnn.pt",
    ),
    "eleven_class_uploader_grouped_v1": (
        ROOT / "data/manifests/eleven_class_uploader_grouped_v1.jsonl",
        ROOT / "models/experimental/eleven_class_cnn.pt",
    ),
}
HISTORY = ROOT / "data/manifests/ground_truth_v1/annotation_history_v1.jsonl"
OUTPUT = ROOT / "data/taxonomy/class_registry_evidence_v1.jsonl"
SUMMARY = ROOT / "data/taxonomy/class_registry_evidence_v1_summary.json"
TARGET_ALIASES = {"Vehicle horn": "Vehicle horn, car horn, honking"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict:
    with TAXONOMY.open(encoding="utf-8", newline="") as stream:
        taxonomy = list(csv.DictReader(stream))
    if len(taxonomy) != 527 or len({row["class_id"] for row in taxonomy}) != 527:
        raise ValueError("Expected 527 distinct canonical AudioSet class IDs")
    by_id = {row["class_id"]: row for row in taxonomy}
    by_name = {row["display_name"]: row["class_id"] for row in taxonomy}
    evidence: dict[str, dict[str, dict]] = defaultdict(dict)
    model_metadata = {}
    for experiment, (manifest, checkpoint_path) in EXPERIMENTS.items():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        trained = set(checkpoint["trained_class_ids"])
        if not trained.issubset(by_id):
            raise ValueError(f"Unknown checkpoint class ID in {experiment}")
        model_metadata[experiment] = {
            "manifest": manifest.relative_to(ROOT).as_posix(),
            "manifest_sha256": sha256(manifest),
            "checkpoint": checkpoint_path.relative_to(ROOT).as_posix(),
            "checkpoint_sha256": sha256(checkpoint_path),
            "trained_class_count": len(trained),
            "initialization": checkpoint["initialization"],
            "pretrained_weights": checkpoint["pretrained_weights"],
        }
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("synthetic") or record["dataset"] == "QuantaSoundSyntheticMixtures":
                continue  # Mixtures do not add independent source evidence.
            for class_id in record["labels"]:
                if class_id not in trained:
                    raise ValueError(f"Manifest label lacks trained output in {experiment}: {class_id}")
                if class_id not in by_id:
                    raise ValueError(f"Unknown manifest class ID: {class_id}")
                item = evidence[class_id].setdefault(experiment, {
                    "label_quality": "dataset_or_clip_level_candidate; exact_crop_presence_unverified",
                    "datasets": {},
                })
                dataset = item["datasets"].setdefault(record["dataset"], {
                    "source_ids": set(), "recording_ids": set(),
                    "source_ids_by_split": defaultdict(set),
                    "group_ids_by_split": defaultdict(set),
                    "label_mapping_evidence": set(), "licenses": set(),
                })
                dataset["source_ids"].add(record["source_id"].casefold())
                dataset["recording_ids"].add(record["recording_id"])
                dataset["source_ids_by_split"][record["split"]].add(record["source_id"].casefold())
                dataset["group_ids_by_split"][record["split"]].add(record["group_id"].casefold())
                dataset["label_mapping_evidence"].add(record["label_source"])
                dataset["licenses"].add(record["license"])
        for class_id in trained:
            evidence[class_id].setdefault(experiment, {"label_quality": "no_positive_manifest_rows", "datasets": {}})

    reviewed = defaultdict(lambda: {"present": 0, "absent": 0, "uncertain": 0,
                                    "inaudible_or_ambiguous": 0, "not_assessable": 0})
    if HISTORY.is_file():
        final_by_review = {}
        for line in HISTORY.read_text(encoding="utf-8").splitlines():
            if line.strip():
                event = json.loads(line)
                if event["kind"] == "adjudication":
                    final_by_review[event["review_id"]] = event
        mapping = {"definitely_present": "present", "definitely_absent": "absent",
                   "uncertain": "uncertain", "inaudible_or_ambiguous": "inaudible_or_ambiguous",
                   "not_assessable": "not_assessable"}
        for event in final_by_review.values():
            for class_id, label in event["labels"].items():
                reviewed[class_id][mapping[label["state"]]] += 1

    output_rows = []
    for row in taxonomy:
        class_id = row["class_id"]
        experiments = {}
        for experiment, item in sorted(evidence[class_id].items()):
            datasets = {}
            for name, dataset in sorted(item["datasets"].items()):
                datasets[name] = {
                    "source_ids": sorted(dataset["source_ids"]),
                    "unique_source_count": len(dataset["source_ids"]),
                    "recording_count": len(dataset["recording_ids"]),
                    "unique_source_count_by_split": {k: len(v) for k, v in sorted(dataset["source_ids_by_split"].items())},
                    "independent_group_count_by_split": {k: len(v) for k, v in sorted(dataset["group_ids_by_split"].items())},
                    "label_mapping_evidence": sorted(dataset["label_mapping_evidence"]),
                    "licenses": sorted(dataset["licenses"]),
                }
            experiments[experiment] = {"label_quality": item["label_quality"], "datasets": datasets}
        output_rows.append({
            "index": int(row["index"]), "class_id": class_id,
            "display_name": row["display_name"], "parent_ids": json.loads(row["parent_ids"]),
            "recognition_status": "experimental_trained" if experiments else "aspirational",
            "recognition_validated": False,
            "separation_available": row["separation_available"].lower() == "true",
            "cancellation_available": row["cancellation_available"].lower() == "true",
            "exact_crop_review": reviewed[class_id], "experiments": experiments,
        })
    OUTPUT.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                              for row in output_rows), encoding="utf-8")
    summary = {
        "schema_version": "1.0", "registry": OUTPUT.relative_to(ROOT).as_posix(),
        "registry_sha256": sha256(OUTPUT), "taxonomy_sha256": sha256(TAXONOMY),
        "class_count": len(output_rows),
        "experimental_trained_classes": sum(bool(row["experiments"]) for row in output_rows),
        "validated_classes": 0,
        "exact_crop_reviewed_positive_labels": sum(row["exact_crop_review"]["present"] for row in output_rows),
        "experiments": model_metadata,
        "meaning": "Candidate label and checkpoint lineage only; not a recognition validation claim",
    }
    SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
