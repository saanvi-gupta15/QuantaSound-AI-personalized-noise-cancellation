"""Audit local QuantaSound sources and write Phase 1 data-readiness proposals.

Read-only with respect to source audio and existing manifests. Generated
proposals and reports are new artifacts; this script does not download or mix.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CLASSES = [
    ("Speech", "/m/09x0r"), ("Music", "/m/04rlf"),
    ("Siren", "/m/03kmc9"), ("Train", "/m/07jdr"),
    ("Computer keyboard", "/m/01m2v"), ("Cat", "/m/01yrx"),
    ("Screaming", "/m/03qc9zr"),
    ("Vehicle horn, car horn, honking", "/m/0912c9"),
    ("Engine", "/m/02mk9"), ("Rain", "/m/06mb1"),
    ("Vacuum cleaner", "/m/0d31p"),
]
MANIFESTS = {
    "ESC-50": [ROOT / "data/manifests/esc50_source_recordings.jsonl"],
    "FSD50K": [ROOT / "data/manifests/fsd50k_focus.jsonl",
               ROOT / "data/manifests/three_sound_experiment.jsonl"],
}
FSD_META = ROOT / "artifacts/fsd50k_metadata"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def canonical_source_id(row: dict[str, Any]) -> str:
    value = str(row.get("source_id") or row.get("recording_id") or "").strip()
    if not value:
        raise ValueError(f"Missing source identity in {row.get('recording_id')}")
    return value.casefold()


def fsd_uploaders() -> dict[str, str]:
    result: dict[str, str] = {}
    for name in ("dev_clips_info_FSD50K.json", "eval_clips_info_FSD50K.json"):
        path = FSD_META / name
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            for source, detail in raw.items():
                uploader = str(detail.get("uploader") or "").strip()
                if uploader:
                    result[str(source)] = uploader
    return result


def esc_uploaders() -> dict[str, str]:
    """Read uploader names from the local ESC-50 attribution file when present."""
    path = ROOT / "data/raw/ESC-50-master/LICENSE"
    result: dict[str, str] = {}
    if path.exists():
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in re.finditer(r"freesound\.org/people/([^/]+)/sounds/(\d+)", text, re.I):
            result[match.group(2)] = match.group(1)
    return result


def resolve_audio(row: dict[str, Any], manifest_path: Path) -> Path:
    path = Path(row["audio_uri"])
    return path if path.is_absolute() else (manifest_path.parent / path).resolve()


def run(output_dir: Path) -> dict[str, Any]:
    output_dir = output_dir if output_dir.is_absolute() else ROOT / output_dir
    output_dir = output_dir.resolve()
    taxonomy = {row["class_id"]: row["display_name"] for row in csv.DictReader(
        (ROOT / "data/taxonomy/quantasound_taxonomy.csv").open(encoding="utf-8-sig", newline=""))}
    id_to_name = {class_id: name for name, class_id in CLASSES}
    class_ids = {class_id for _, class_id in CLASSES}
    uploader_by_id = {**esc_uploaders(), **fsd_uploaders()}
    raw: list[dict[str, Any]] = []
    manifest_counts = {}
    for dataset, paths in MANIFESTS.items():
        for path in paths:
            rows = read_jsonl(path)
            manifest_counts[str(path.relative_to(ROOT))] = len(rows)
            # A source-only ESC manifest is preferred; FSD manifests overlap by design.
            for row in rows:
                if row.get("synthetic") or row.get("dataset") == "UserProvidedSound":
                    continue
                if row.get("dataset") != dataset:
                    continue
                item = dict(row)
                item["_manifest"] = path
                item["_global_source_id"] = canonical_source_id(row)
                item["_uploader"] = uploader_by_id.get(str(row.get("source_id", "")).split(":")[-1])
                raw.append(item)

    # Collapse duplicate manifest entries for the same underlying recording.
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw:
        grouped[row["_global_source_id"]].append(row)
    sources: list[dict[str, Any]] = []
    duplicate_records = []
    for source_id, entries in sorted(grouped.items()):
        ds = {entry["dataset"] for entry in entries}
        splits = {entry["split"] for entry in entries}
        labels = sorted(set().union(*(set(e.get("labels", [])) for e in entries)))
        groups = sorted({str(e.get("group_id")) for e in entries})
        uploaders = sorted({e["_uploader"] for e in entries if e.get("_uploader")})
        paths = sorted({resolve_audio(e, e["_manifest"]).relative_to(ROOT).as_posix()
                        for e in entries})
        existing = [Path(p).is_file() for p in paths]
        splits_by_ds = {dataset: sorted({e["split"] for e in entries if e["dataset"] == dataset}) for dataset in ds}
        if len(entries) > 1:
            duplicate_records.append({"global_source_id": source_id,
                "datasets": sorted(ds), "manifest_entry_count": len(entries),
                "splits": sorted(splits), "split_conflict": len(splits) > 1,
                "source_groups": groups, "audio_paths": paths})
        sources.append({
            "recording_id": entries[0]["recording_id"],
            "global_source_id": source_id,
            "dataset": "+".join(sorted(ds)),
            "dataset_source_ids": sorted({str(e.get("source_id", "")) for e in entries}),
            "source_group_ids": groups,
            "uploader_ids_or_names": uploaders,
            "split": next(iter(splits)) if len(splits) == 1 else "conflict",
            "splits_by_dataset": splits_by_ds,
            "labels": [c for c in labels if c in class_ids],
            "candidate_positive_classes": [id_to_name[c] for c in labels if c in class_ids],
            "crop_start_s": [e.get("source_crop_start_s", e.get("mixture_crop_starts_s")) for e in entries],
            "crop_duration_s": [e.get("duration_s") for e in entries],
            "crop_presence_status": {id_to_name[c]: "unknown_pending_human_crop_review"
                                     for c in labels if c in class_ids},
            "verified_negative_classes": [],
            "trusted_positive_classes": [],
            "label_evidence": sorted({str(e.get("label_source") or "") for e in entries}),
            "audio_paths": paths,
            "audio_present": bool(existing) and all(existing),
            "license_evidence": sorted({str(e.get("license") or "") for e in entries}),
            "manifest_sources": sorted({str(e["_manifest"].relative_to(ROOT)) for e in entries}),
        })

    # Dataset overlap and split/uploader leakage audit.
    esc_ids = {x["global_source_id"] for x in sources if "ESC-50" in x["dataset"]}
    fsd_ids = {x["global_source_id"] for x in sources if "FSD50K" in x["dataset"]}
    cross_duplicates = sorted(esc_ids & fsd_ids)
    uploader_splits: dict[str, set[str]] = defaultdict(set)
    uploader_datasets: dict[str, set[str]] = defaultdict(set)
    uploader_scope_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    group_splits: dict[str, set[str]] = defaultdict(set)
    for row in sources:
        for group_id in row["source_group_ids"]:
            group_splits[group_id].add(row["split"])
        for uploader in row["uploader_ids_or_names"]:
            uploader_splits[uploader].add(row["split"])
            uploader_datasets[uploader].add(row["dataset"])
            for dataset in row["dataset"].split("+"):
                uploader_scope_splits[(dataset, uploader)].add(row["split"])
    uploader_split_detail = {u: sorted(splits) for u, splits in uploader_splits.items() if len(splits) > 1}
    cross_split_uploaders = sorted(uploader_split_detail)
    cross_dataset_uploaders = sorted(u for u, ds in uploader_datasets.items() if len(ds) > 1)
    uploader_leakage_by_dataset = {}
    for dataset in ("ESC-50", "FSD50K"):
        affected = {u: sorted(splits) for (ds, u), splits in uploader_scope_splits.items()
                    if ds == dataset and len(splits) > 1}
        uploader_leakage_by_dataset[dataset] = {
            "uploaders_in_multiple_splits": len(affected),
            "split_pair_counts": {"train_validation": sum(set(v) == {"train", "validation"} for v in affected.values()),
                                  "train_test": sum(set(v) == {"train", "test"} for v in affected.values()),
                                  "validation_test": sum(set(v) == {"validation", "test"} for v in affected.values()),
                                  "all_three": sum(set(v) == {"train", "validation", "test"} for v in affected.values())},
        }
    group_split_conflicts = {group: sorted(splits) for group, splits in group_splits.items()
                             if len(splits) > 1}
    split_conflicts = [row for row in sources if row["split"] == "conflict"]

    counts = {}
    for name, class_id in CLASSES:
        counts[name] = {}
        for split in ("train", "validation", "test"):
            eligible = [s for s in sources if s["split"] == split and class_id in s["labels"]]
            counts[name][split] = {
                "source_labeled_candidates": len(eligible),
                "trusted_crop_positives": sum(name in s["trusted_positive_classes"] for s in eligible),
                "unknown_crop_positives_pending_review": sum(name in s["crop_presence_status"] for s in eligible),
                "verified_negatives": sum(name in s["verified_negative_classes"] for s in eligible),
                "audio_files_present": sum(s["audio_present"] for s in eligible),
                "distinct_global_source_ids": len({s["global_source_id"] for s in eligible}),
                "distinct_uploaders_known": len({u for s in eligible for u in s["uploader_ids_or_names"]}),
            }

    # Only source-level single-label FSD clips are plausible clean-separation candidates;
    # crop and actual isolation remain unreviewed.
    separation = {}
    for name, class_id in (("Siren", "/m/03kmc9"), ("Music", "/m/04rlf")):
        separation[name] = {}
        for split in ("train", "validation", "test"):
            candidates = [s for s in sources if s["split"] == split and "FSD50K" in s["dataset"]
                          and class_id in s["labels"] and len(s["labels"]) == 1]
            separation[name][split] = {"single_focus_label_candidates": len(candidates),
                "crop_presence_verified": 0, "acoustically_isolated_verified": 0,
                "distinct_sources": len({s["global_source_id"] for s in candidates})}

    # Materialized versioned source proposal. No negative labels are inferred.
    out_manifest = output_dir / "phase1_sources_v1.jsonl"
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest.open("w", encoding="utf-8", newline="\n") as stream:
        for source in sources:
            stream.write(json.dumps(source, ensure_ascii=False, sort_keys=True) + "\n")

    queue_path = output_dir / "phase1_crop_review_queue_v1.csv"
    with queue_path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["recording_id", "global_source_id", "dataset", "split", "audio_path",
                  "crop_start_s", "crop_duration_s", "candidate_positive_classes",
                  "crop_presence", "verified_negative_classes", "reviewer", "notes"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for source in sources:
            writer.writerow({"recording_id": source["recording_id"],
                "global_source_id": source["global_source_id"], "dataset": source["dataset"],
                "split": source["split"], "audio_path": source["audio_paths"][0] if source["audio_paths"] else "",
                "crop_start_s": json.dumps(source["crop_start_s"]),
                "crop_duration_s": json.dumps(source["crop_duration_s"]),
                "candidate_positive_classes": ";".join(source["candidate_positive_classes"]),
                "crop_presence": "unknown", "verified_negative_classes": "",
                "reviewer": "", "notes": "Listen to exact crop; list only audible target sounds."})

    report = {
        "schema_version": "1.0", "phase": "Phase 1 Data Readiness",
        "manifest_proposal_version": "phase1_sources_v1",
        "source_manifests": manifest_counts,
        "source_record_counts": {dataset: sum(dataset in s["dataset"] for s in sources)
                                  for dataset in ("ESC-50", "FSD50K")},
        "unique_global_source_ids": len(sources),
        "duplicate_manifest_entries_collapsed": sum(max(0, len(g)-1) for g in grouped.values()),
        "cross_dataset_duplicate_source_ids": cross_duplicates,
        "same_source_split_conflicts": [{"source_id": s["global_source_id"], "split": s["split"],
                                          "splits_by_dataset": s["splits_by_dataset"]} for s in split_conflicts],
        "source_group_split_conflicts": group_split_conflicts,
        "cross_split_uploader_ids": cross_split_uploaders,
        "cross_split_uploader_split_detail": uploader_split_detail,
        "uploader_leakage_by_dataset": uploader_leakage_by_dataset,
        "cross_dataset_uploader_ids": cross_dataset_uploaders,
        "class_source_counts": counts,
        "separation_candidate_counts": separation,
        "label_reliability_decision": {
            "trusted_crop_positives": 0,
            "verified_crop_negatives": 0,
            "unknown_crop_label_rows": len(sources),
            "reason": "Existing data has clip-level/category labels and crop offsets but no human-reviewed event-presence annotations for the exact selected four-second crops. No crop positives or negatives are promoted to trusted labels without review.",
        },
        "split_policy": "Keep global Freesound source ID and uploader/session within a single split across datasets. Any cross-dataset duplicate must be assigned to one split globally; quarantine unresolved uploader overlap before training/evaluation.",
        "class_imbalance_recommendation": "Training-only class/source-balanced sampling and capped positive weights; do not resample or select recipes using validation/test counts. Keep rare classes experimental until sufficient independent train groups exist.",
        "storage_and_compute": {
            "free_disk_bytes_observed": __import__("shutil").disk_usage(ROOT).free,
            "raw_audio_bytes_observed": sum(p.stat().st_size for p in (ROOT / "data/raw").rglob("*") if p.is_file()),
            "archive_downloads": "None",
            "mixtures_generated": 0,
            "cpu": "Existing CPU-only PyTorch; 8 GB system RAM; no CUDA",
            "next_phase": "Run isolated resource benchmarks first; generate fixed validation/test mixture sets only after source-crop review, under a defined disk cap. Do not add UrbanSound8K/FUSS on this machine.",
        },
        "readiness_decision": "NOT READY for supervised mixed-sound training or Siren-Music separation until crop-level event review is complete. Source identity/split audit and candidate counts are available; labels currently support candidate pools only.",
        "proposal_manifest": str(out_manifest.relative_to(ROOT)).replace("\\", "/"),
        "crop_review_queue": str(queue_path.relative_to(ROOT)).replace("\\", "/"),
        "source_hash": hashlib.sha256(out_manifest.read_bytes()).hexdigest(),
    }
    report_path = output_dir / "phase1_data_readiness_v1.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/manifests/proposals/phase1_v1")
    args = parser.parse_args()
    result = run(args.output_dir)
    print(json.dumps({k: result[k] for k in (
        "source_record_counts", "unique_global_source_ids", "duplicate_manifest_entries_collapsed",
        "cross_dataset_duplicate_source_ids", "same_source_split_conflicts",
        "cross_split_uploader_ids", "class_source_counts", "separation_candidate_counts",
        "label_reliability_decision", "readiness_decision", "proposal_manifest", "source_hash")},
        indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
