"""Versioned, append-only human ground-truth workflow. No automatic labels."""
from __future__ import annotations

import csv
import hashlib
import json
import threading
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "data/manifests/proposals/phase1_v1/phase1_exact_crop_review_queue_v2.csv"
SOURCES = ROOT / "data/manifests/proposals/phase1_v1/phase1_sources_v1.jsonl"
EXPERIMENT = ROOT / "data/manifests/eleven_class_uploader_grouped_v1.jsonl"
TAXONOMY = ROOT / "data/taxonomy/eleven_class_taxonomy_v1.csv"
INDEX = ROOT / "data/manifests/ground_truth_v1/review_manifest_v1.jsonl"
HISTORY = ROOT / "data/manifests/ground_truth_v1/annotation_history_v1.jsonl"
PROTOCOL = ROOT / "data/manifests/ground_truth_v1/evaluation_protocol_v1.json"
_WRITE_LOCK = threading.Lock()
STATES = {"definitely_present", "definitely_absent", "uncertain", "inaudible_or_ambiguous", "not_assessable"}
KNOWN = {"definitely_present", "definitely_absent"}


def rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def digest(path: Path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def targets():
    with TAXONOMY.open(encoding="utf-8", newline="") as stream:
        return {r["display_name"].replace("Vehicle horn, car horn, honking", "Vehicle horn"): r["class_id"]
                for r in csv.DictReader(stream)}


def build_review_manifest():
    source_by_id = {r["global_source_id"]: r for r in rows(SOURCES)}
    split_by_source = {}
    for r in rows(EXPERIMENT):
        source_id = r["source_id"].casefold()
        if source_id in split_by_source and split_by_source[source_id] != r["split"]:
            raise ValueError(f"Source split conflict: {source_id}")
        split_by_source[source_id] = r["split"]
    target_ids = targets()
    result = []
    with QUEUE.open(encoding="utf-8", newline="") as stream:
        for item in csv.DictReader(stream):
            source = source_by_id[item["global_source_id"]]
            uploaders = [u.strip().casefold() for u in source["uploader_ids_or_names"] if u.strip()]
            audio_path = (ROOT / item["audio_path"]).resolve()
            audio_path.relative_to(ROOT)
            if not audio_path.is_file():
                raise ValueError(f"Missing review audio: {audio_path}")
            result.append({
                "audio_sha256": digest(audio_path),
                "schema_version": "1.0", "review_id": item["review_id"],
                "recording_id": item["recording_id"], "source_id": item["global_source_id"],
                "dataset": item["dataset"], "audio_path": item["audio_path"],
                "crop_start_s": float(item["model_crop_start_s"]),
                "crop_end_s": float(item["model_crop_start_s"]) + float(item["model_crop_duration_s"]),
                "uploader_ids": uploaders, "source_group_ids": source["source_group_ids"],
                "session_id": None, "group_identity_status": "uploader_known_session_unknown" if len(uploaders) == 1 else "quarantine_group_unclear",
                "experiment_split_for_traceability": split_by_source.get(item["global_source_id"], None),
                "original_split_for_traceability": item["existing_split_for_review_only"],
                "dataset_candidate_labels": [s for s in item["candidate_positive_classes"].split(";") if s],
                "target_class_ids": target_ids,
                "existing_model_predictions": None,
                "prediction_status": "withheld_until_independent_review",
                "annotation_status_at_creation": "unreviewed", "status_source": "annotation_history_v1.jsonl",
                "final_adjudicated_labels": None,
                "source_license_evidence": source["license_evidence"],
            })
    if len(result) != 3197 or len({r["review_id"] for r in result}) != 3197:
        raise ValueError("Expected 3,197 distinct exact crops")
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    if INDEX.exists() and HISTORY.exists() and HISTORY.stat().st_size:
        raise ValueError("Review index is already active; do not rebuild over annotation history")
    INDEX.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in result), encoding="utf-8")
    HISTORY.touch(exist_ok=True)
    return {"rows": len(result), "sha256": digest(INDEX), "quarantined": sum(r["group_identity_status"] == "quarantine_group_unclear" for r in result)}


def latest_events():
    result = defaultdict(dict)
    if not HISTORY.exists():
        return result
    for event in rows(HISTORY):
        result[event["review_id"]][event["reviewer_id"] if event["kind"] == "independent_review" else "__adjudication__"] = event
    return result


def validate_labels(labels, class_ids, duration):
    if set(labels) != set(class_ids):
        raise ValueError("Exactly one state is required for each target class")
    for class_id, annotation in labels.items():
        if annotation.get("state") not in STATES:
            raise ValueError(f"Invalid state for {class_id}")
        confidence = annotation.get("confidence")
        if confidence is not None and not (0 <= confidence <= 1):
            raise ValueError("Confidence must be in [0, 1]")
        intervals = annotation.get("intervals_s", [])
        if annotation["state"] != "definitely_present" and intervals:
            raise ValueError("Only present events can have intervals")
        if any(len(v) != 2 or not (0 <= v[0] < v[1] <= duration) for v in intervals):
            raise ValueError("Intervals must fall inside the crop")


def append_event(event):
    with _WRITE_LOCK:
        return _append_event_unlocked(event)


def _append_event_unlocked(event):
    index = {r["review_id"]: r for r in rows(INDEX)}
    review_id = event.get("review_id")
    if review_id not in index:
        raise ValueError("Unknown review ID")
    item = index[review_id]
    reviewer = event.get("reviewer_id", "").strip()
    if not reviewer or reviewer == "__adjudication__":
        raise ValueError("Named reviewer is required")
    kind = event.get("kind")
    if kind not in {"independent_review", "adjudication"}:
        raise ValueError("Invalid event kind")
    validate_labels(event.get("labels", {}), item["target_class_ids"].values(), item["crop_end_s"] - item["crop_start_s"])
    previous = latest_events().get(review_id, {})
    if kind == "independent_review":
        if event.get("predictions_viewed_before_review") is not False:
            raise ValueError("Independent review must be blind to model predictions")
        if "__adjudication__" in previous:
            raise ValueError("Adjudicated crop is locked")
        if reviewer not in previous and len([k for k in previous if k != "__adjudication__"]) >= 2:
            raise ValueError("Exactly two independent reviewers are allowed")
    else:
        if "__adjudication__" in previous:
            raise ValueError("Adjudicated crop is locked")
        independent = [v for k, v in previous.items() if k != "__adjudication__"]
        if len(independent) < 2:
            raise ValueError("Adjudication requires two distinct independent reviewers")
        if reviewer in {v["reviewer_id"] for v in independent}:
            raise ValueError("Adjudicator must be a third person")
    if event.get("assessment_confidence") is not None and not 0 <= event["assessment_confidence"] <= 1:
        raise ValueError("Assessment confidence must be in [0, 1]")
    if not isinstance(event.get("other_audible_sounds", []), list):
        raise ValueError("Other audible sounds must be a list")
    stored = {"schema_version": "1.0", "event_id": None,
              "kind": kind, "review_id": review_id, "reviewer_id": reviewer,
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "predictions_viewed_before_review": event.get("predictions_viewed_before_review"),
              "labels": event["labels"], "notes": event.get("notes", ""),
              "assessment_confidence": event.get("assessment_confidence"),
              "other_audible_sounds": event.get("other_audible_sounds", []),
              "source": "human_listening"}
    stored["event_id"] = hashlib.sha256(json.dumps(stored, sort_keys=True).encode()).hexdigest()[:24]
    with HISTORY.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(stored, ensure_ascii=False, sort_keys=True) + "\n")
    return stored


def status_report():
    events = latest_events()
    count = Counter()
    disagreements = []
    for item in rows(INDEX):
        pair = events.get(item["review_id"], {})
        independent = [v for k, v in pair.items() if k != "__adjudication__"]
        if "__adjudication__" in pair:
            count["adjudicated"] += 1
        elif len(independent) >= 2:
            count["two_reviews"] += 1
        elif len(independent) == 1:
            count["one_review"] += 1
        else:
            count["unreviewed"] += 1
        if len(independent) >= 2:
            first, second = independent[:2]
            differing = [class_id for class_id in item["target_class_ids"].values()
                         if first["labels"][class_id]["state"] != second["labels"][class_id]["state"]]
            if differing:
                disagreements.append({"review_id": item["review_id"], "class_ids": differing})
    return {"total": 3197, "status_counts": dict(count), "disagreements": disagreements,
            "history_sha256": digest(HISTORY)}


def export_ground_truth(path: Path, *, freeze=False):
    report = status_report()
    if freeze and report["status_counts"].get("adjudicated", 0) != report["total"]:
        raise ValueError("Freeze requires independent review and final adjudication for all 3,197 crops")
    events = latest_events()
    output = []
    for item in rows(INDEX):
        if freeze and digest(ROOT / item["audio_path"]) != item["audio_sha256"]:
            raise ValueError(f"Audio changed since review index: {item['review_id']}")
        final = events.get(item["review_id"], {}).get("__adjudication__")
        labels = final["labels"] if final else None
        output.append({"schema_version": "1.0", "review_id": item["review_id"],
                       "recording_id": item["recording_id"], "source_id": item["source_id"],
                       "uploader_ids": item["uploader_ids"], "session_id": item["session_id"],
                       "audio_path": item["audio_path"], "audio_sha256": item["audio_sha256"],
                       "crop_start_s": item["crop_start_s"],
                       "crop_end_s": item["crop_end_s"], "experiment_split_for_traceability": item["experiment_split_for_traceability"],
                       "final_labels": labels, "other_audible_sounds": final["other_audible_sounds"] if final else [],
                       "label_provenance_event_id": final["event_id"] if final else None,
                       "annotation_status": "adjudicated" if final else "pending"})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in output), encoding="utf-8")
    metadata = {"schema_version": "1.0", "frozen": freeze, "ground_truth_sha256": digest(path),
                "review_index_sha256": digest(INDEX), "annotation_history_sha256": digest(HISTORY),
                "recordings": len(output), "adjudicated": report["status_counts"].get("adjudicated", 0),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "target_taxonomy_sha256": digest(TAXONOMY),
                "evaluation_protocol_sha256": digest(PROTOCOL)}
    path.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata
