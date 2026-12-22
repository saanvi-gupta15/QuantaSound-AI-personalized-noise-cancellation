"""Build a 527-class evidence ledger from local source manifests, without training.

Only source-level labels are counted. A tag never becomes a trusted crop label.
The frozen uploader split is used solely to detect leakage and report coverage.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAXONOMY = ROOT / "data/taxonomy/quantasound_taxonomy.csv"
SOURCE_MANIFESTS = (
    ROOT / "data/manifests/esc50_source_recordings.jsonl",
    ROOT / "data/manifests/fsd50k_focus.jsonl",
    ROOT / "data/manifests/three_sound_experiment.jsonl",
)
SPLIT_MANIFEST = ROOT / "data/manifests/eleven_class_uploader_grouped_v1.jsonl"
DEFAULT_OUTPUT = ROOT / "data/research/local_class_evidence_v1.json"
REVIEW_QUEUE = ROOT / "data/manifests/proposals/phase1_v1/phase1_exact_crop_review_queue_v2.csv"


def rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{number}: invalid JSON") from error


def canonical_source_id(value: str) -> str:
    value = str(value).strip().lower()
    if value.startswith("freesound:"):
        return value
    raise ValueError(f"Source ID has no recognized global namespace: {value!r}")


def build() -> dict:
    with TAXONOMY.open(encoding="utf-8", newline="") as stream:
        taxonomy = list(csv.DictReader(stream))
    class_ids = {row["class_id"] for row in taxonomy}
    if len(taxonomy) != 527 or len(class_ids) != 527:
        raise ValueError("Expected 527 distinct AudioSet annotated classes")

    group_split: dict[str, str] = {}
    source_group: dict[str, str] = {}
    source_split: dict[str, str] = {}
    for item in rows(SPLIT_MANIFEST):
        source = canonical_source_id(item["source_id"])
        group = item["group_id"]
        split = item["split"]
        if not group.startswith("freesound_uploader:") or group.endswith(":"):
            raise ValueError(f"Missing uploader group for {source}")
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Invalid split for {source}: {split}")
        for mapping, key, value in ((group_split, group, split),
                                    (source_group, source, group),
                                    (source_split, source, split)):
            if key in mapping and mapping[key] != value:
                raise ValueError(f"Cross-split/source conflict for {key}")
            mapping[key] = value

    sources: dict[str, dict] = {}
    unknown_label_ids: set[str] = set()
    for manifest in SOURCE_MANIFESTS:
        for item in rows(manifest):
            if not str(item["source_id"]).lower().startswith("freesound:"):
                continue  # User diagnostics are not benchmark training evidence.
            source = canonical_source_id(item["source_id"])
            if source not in source_group:
                raise ValueError(f"Source absent from uploader split: {source}")
            current = sources.setdefault(source, {"datasets": set(), "licenses": set(),
                                                  "labels": set(), "recordings": set()})
            current["datasets"].add(item["dataset"])
            current["licenses"].add(item.get("license", "unrecorded"))
            current["recordings"].add(item["recording_id"])
            for label in item.get("labels", []):
                if label in class_ids:
                    current["labels"].add(label)
                else:
                    unknown_label_ids.add(label)

    class_sources: dict[str, set[str]] = defaultdict(set)
    for source, item in sources.items():
        for label in item["labels"]:
            class_sources[label].add(source)

    names_to_ids = {row["display_name"]: row["class_id"] for row in taxonomy}
    names_to_ids["Vehicle horn"] = names_to_ids["Vehicle horn, car horn, honking"]
    reviewed_positive: dict[str, set[str]] = defaultdict(set)
    reviewed_negative: dict[str, set[str]] = defaultdict(set)
    with REVIEW_QUEUE.open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            review_id = item["review_id"]
            for name in ("Speech", "Music", "Siren", "Train", "Computer keyboard", "Cat",
                         "Screaming", "Vehicle horn", "Engine", "Rain", "Vacuum cleaner"):
                status = item[name].strip().lower()
                if status not in {"unknown", "uncertain", "present", "absent"}:
                    raise ValueError(f"Invalid crop review state: {review_id} {name}={status}")
                if status in {"present", "absent"}:
                    if not item["reviewer"].strip():
                        raise ValueError(f"Definite crop label lacks reviewer: {review_id} {name}")
                    label = names_to_ids.get(name)
                    if label is None:
                        raise ValueError(f"Review name not in taxonomy: {name}")
                    (reviewed_positive if status == "present" else reviewed_negative)[label].add(review_id)

    evidence = []
    for row in taxonomy:
        class_id = row["class_id"]
        ids = sorted(class_sources[class_id])
        by_split = {}
        for split in ("train", "validation", "test"):
            split_ids = [source for source in ids if source_split[source] == split]
            by_split[split] = {"source_count": len(split_ids),
                               "uploader_group_count": len({source_group[s] for s in split_ids})}
        evidence.append({
            "class_id": class_id,
            "display_name": row["display_name"],
            "parent_ids": json.loads(row["parent_ids"]),
            "recognition_status": "weak_source_label_evidence_only" if ids else "no_local_label_evidence",
            "recognition_validated": False,
            "temporal_detection_validated": False,
            "separation_validated": False,
            "source_label_count": len(ids),
            "source_ids": ids,
            "datasets": sorted({d for s in ids for d in sources[s]["datasets"]}),
            "licenses": sorted({license for s in ids for license in sources[s]["licenses"]}),
            "by_frozen_uploader_split": by_split,
            "reviewed_exact_crop_positive_count": len(reviewed_positive[class_id]),
            "reviewed_exact_crop_negative_count": len(reviewed_negative[class_id]),
        })

    return {"schema_version": "1.0", "purpose": "source-level research evidence; no class is validated",
            "taxonomy_class_count": len(taxonomy), "global_source_count": len(sources),
            "recording_count": sum(len(item["recordings"]) for item in sources.values()),
            "uploader_group_count": len(group_split),
            "unmapped_local_label_ids": sorted(unknown_label_ids),
            "source_manifests": [str(p.relative_to(ROOT)) for p in SOURCE_MANIFESTS],
            "split_manifest": str(SPLIT_MANIFEST.relative_to(ROOT)),
            "label_policy": "weak clip/source labels are candidates; missing tags and exact crops are unknown",
            "classes": evidence}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = build()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("taxonomy_class_count", "global_source_count",
                                                  "recording_count", "uploader_group_count",
                                                  "unmapped_local_label_ids")}, indent=2))


if __name__ == "__main__":
    main()
