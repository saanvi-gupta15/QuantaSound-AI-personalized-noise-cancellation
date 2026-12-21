"""Prepare a source and uploader disjoint, weak-label 11-class experiment."""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_PROPOSAL = ROOT / "data/manifests/proposals/phase1_v1/phase1_sources_v1.jsonl"
MANIFEST = ROOT / "data/manifests/eleven_class_uploader_grouped_v1.jsonl"
TAXONOMY = ROOT / "data/taxonomy/eleven_class_taxonomy_v1.csv"
REPORT = ROOT / "data/manifests/eleven_class_uploader_grouped_v1_report.json"
CLASS_NAMES = (
    "Speech", "Music", "Siren", "Train", "Computer keyboard", "Cat",
    "Screaming", "Vehicle horn, car horn, honking", "Engine", "Rain", "Vacuum cleaner",
)
SPLITS = ("train", "validation", "test")
RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


def choose_splits(sources: list[dict], seed: int = 2026) -> dict[str, str]:
    by_group: dict[str, list[dict]] = defaultdict(list)
    for source in sources:
        uploaders = source.get("uploader_ids_or_names", [])
        if len(uploaders) != 1 or not uploaders[0].strip():
            continue
        by_group[uploaders[0].strip().casefold()].append(source)
    group_names = sorted(by_group)
    total_classes = Counter(c for source in sources for c in source["candidate_positive_classes"])
    best_assignment: dict[str, str] | None = None
    best_score = float("inf")
    for trial in range(400):
        rng = random.Random(seed + trial)
        shuffled = group_names.copy()
        rng.shuffle(shuffled)
        assignment = {}
        for group in shuffled:
            value = rng.random()
            assignment[group] = "train" if value < .70 else "validation" if value < .85 else "test"
        source_counts = Counter(assignment[group] for group, members in by_group.items()
                                for _ in members)
        class_counts = {split: Counter(c for group, members in by_group.items()
                                       if assignment[group] == split
                                       for source in members
                                       for c in source["candidate_positive_classes"])
                        for split in SPLITS}
        score = sum(abs(source_counts[split] / len(sources) - RATIOS[split])
                    for split in SPLITS)
        for name, count in total_classes.items():
            score += sum(abs(class_counts[split][name] / count - RATIOS[split])
                         for split in SPLITS)
            score += sum(2.0 for split in ("validation", "test")
                         if class_counts[split][name] < 2)
        if score < best_score:
            best_score, best_assignment = score, assignment
    assert best_assignment is not None
    return best_assignment


def main() -> None:
    sources = [json.loads(line) for line in SOURCE_PROPOSAL.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    with (ROOT / "data/taxonomy/quantasound_taxonomy.csv").open(encoding="utf-8", newline="") as stream:
        canonical = {row["display_name"]: row for row in csv.DictReader(stream)}
    class_ids = {name: canonical[name]["class_id"] for name in CLASS_NAMES}
    groups = choose_splits(sources)
    with TAXONOMY.open("w", encoding="utf-8", newline="") as stream:
        fields = ["index", "class_id", "display_name", "parent_ids", "recognition_status",
                  "recognition_validated", "separation_available", "cancellation_available"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, name in enumerate(CLASS_NAMES):
            row = {field: canonical[name][field] for field in fields if field != "index"}
            row["index"] = index
            writer.writerow(row)

    counts = {split: Counter() for split in SPLITS}
    rows = []
    quarantined = []
    for source in sources:
        uploaders = source.get("uploader_ids_or_names", [])
        if len(uploaders) != 1 or not uploaders[0].strip():
            quarantined.append(source["global_source_id"])
            continue
        uploader = uploaders[0].strip().casefold()
        split = groups[uploader]
        positives = sorted(class_ids[name] for name in source["candidate_positive_classes"]
                           if name in class_ids)
        # ESC-50's assigned category supplies benchmark negatives for other
        # mapped categories. FSD50K missing weak tags remain unknown.
        observed = sorted(class_ids.values()) if source["dataset"] == "ESC-50" else positives
        for index, raw_path in enumerate(source["audio_paths"]):
            path = Path(raw_path)
            duration = source["crop_duration_s"][index]
            row = {
                "recording_id": f"{source['dataset']}:{path.name}",
                "group_id": f"freesound_uploader:{uploader}",
                "dataset": source["dataset"],
                "dataset_version": "local_phase1_source_proposal_v1",
                "source_id": source["global_source_id"],
                "audio_uri": f"../raw/{path.relative_to('data/raw').as_posix()}",
                "sample_rate": 16000 if source["dataset"] == "FSD50K" else 44100,
                "channels": 1,
                "duration_s": float(duration),
                "labels": positives,
                "label_completeness": "weak",
                "observed_labels": observed,
                "label_source": "; ".join(source["label_evidence"]),
                "license": "; ".join(source["license_evidence"]),
                "attribution": "; ".join(source["uploader_ids_or_names"]),
                "split": split,
            }
            rows.append(row)
            counts[split].update(positives)
    MANIFEST.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                        encoding="utf-8")
    support = {split: {name: counts[split][class_id] for name, class_id in class_ids.items()}
               for split in SPLITS}
    uploader_support = {
        split: {name: len({row["group_id"] for row in rows
                           if row["split"] == split and class_id in row["labels"]})
                for name, class_id in class_ids.items()}
        for split in SPLITS
    }
    report = {
        "schema_version": "1.0",
        "purpose": "Research candidate only; no class is validated for real mixtures",
        "split_unit": "case-folded Freesound uploader identity across ESC-50 and FSD50K",
        "split_selection": "400 seeded group assignments scored using source-level candidate labels only",
        "label_assumption": "ESC-50 assigned category is positive and other candidate categories are benchmark negatives; these are not human-verified absent acoustic events. FSD50K missing weak tags are unknown and masked.",
        "source_positive_crops_verified": 0,
        "recording_rows": len(rows),
        "quarantined_source_ids": quarantined,
        "split_recording_counts": dict(Counter(row["split"] for row in rows)),
        "candidate_recording_support": support,
        "candidate_uploader_support": uploader_support,
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "taxonomy_sha256": hashlib.sha256(TAXONOMY.read_bytes()).hexdigest(),
        "user_audio": "Excluded from all splits; diagnostic only",
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("recording_rows", "quarantined_source_ids",
                      "split_recording_counts", "candidate_recording_support")}, indent=2))


if __name__ == "__main__":
    main()
