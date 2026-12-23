"""Versioned, append-only human ground-truth workflow. No automatic labels."""
from __future__ import annotations

import csv
import hashlib
import json
import re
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
PILOT = ROOT / "data/manifests/ground_truth_v1/pilot_50_manifest_v1.jsonl"
REAL34_ROSTER = ROOT / "data/manifests/proposals/real_collection_34_v1/RECORDING_COHORT_34_V1.csv"
REAL34_REVIEW = ROOT / "data/raw/real_collection_50_v1/review_34_manifest_v1.jsonl"
REAL34_HISTORY = ROOT / "data/raw/real_collection_50_v1/review_34_history_v1.jsonl"
CLARIFICATION_QUEUE = ROOT / "data/manifests/ground_truth_v1/pilot_50_clarification_queue_v1.jsonl"
CLARIFICATION_HISTORY = ROOT / "data/manifests/ground_truth_v1/pilot_50_clarification_history_v1.jsonl"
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
        if event["kind"] == "pilot_annotation":
            continue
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


PILOT_ID = "pilot_50_v1"
PILOT_SEED = 20261222


def _pilot_selection():
    """Deterministic train-only, dataset-balanced, tag-stratified listening sample."""
    eligible = [item for item in rows(INDEX)
                if item["experiment_split_for_traceability"] == "train"
                and item["group_identity_status"] != "quarantine_group_unclear"]
    selected = {}
    used_sources = set()
    for dataset in ("ESC-50", "FSD50K"):
        pool = [item for item in eligible if item["dataset"] == dataset]
        buckets = defaultdict(list)
        for item in pool:
            for tag in item["dataset_candidate_labels"] or ["__no_focus_tag__"]:
                buckets[tag].append(item)
        for tag, items in buckets.items():
            items.sort(key=lambda item: hashlib.sha256(
                f"{PILOT_SEED}:{dataset}:{tag}:{item['review_id']}".encode()).hexdigest())
        tags = sorted(buckets, key=lambda tag: (len(buckets[tag]), tag))
        chosen = []
        while len(chosen) < 25:
            progress = False
            for tag in tags:
                while buckets[tag] and buckets[tag][0]["source_id"].casefold() in used_sources:
                    buckets[tag].pop(0)
                if not buckets[tag]:
                    continue
                item = buckets[tag].pop(0)
                used_sources.add(item["source_id"].casefold())
                chosen.append(item)
                progress = True
                if len(chosen) == 25:
                    break
            if not progress:
                raise ValueError(f"Insufficient distinct {dataset} training sources for the pilot")
        selected[dataset] = chosen
    # Alternate datasets so a reviewer sees both recording domains throughout.
    interleaved = [item for pair in zip(selected["ESC-50"], selected["FSD50K"])
                   for item in pair]
    if len(interleaved) != 50 or len({item["recording_id"] for item in interleaved}) != 50 \
            or len({item["source_id"].casefold() for item in interleaved}) != 50:
        raise ValueError("Pilot selection is not 50 distinct recordings and sources")
    index_sha = digest(INDEX)
    return [{"schema_version": "1.0", "pilot_id": PILOT_ID, "pilot_order": i + 1,
             "selection_seed": PILOT_SEED, "review_index_sha256": index_sha,
             "review_id": item["review_id"], "recording_id": item["recording_id"],
             "source_id": item["source_id"], "dataset": item["dataset"],
             "audio_path": item["audio_path"], "audio_sha256": item["audio_sha256"],
             "crop_start_s": item["crop_start_s"], "crop_end_s": item["crop_end_s"],
             "experiment_split_for_traceability": item["experiment_split_for_traceability"]}
            for i, item in enumerate(interleaved)]


def build_pilot_manifest(path: Path = PILOT):
    selected = _pilot_selection()
    serialized = "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
                         for item in selected)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != serialized:
            raise ValueError("Existing pilot manifest differs; never replace an active selection")
    else:
        path.write_text(serialized, encoding="utf-8")
    return {"pilot_id": PILOT_ID, "recordings": 50, "dataset_counts": {"ESC-50": 25, "FSD50K": 25},
            "manifest_sha256": digest(path), "review_index_sha256": digest(INDEX),
            "history_path": str(HISTORY)}


def pilot_latest(reviewer_id: str, history_path: Path = HISTORY):
    latest = {}
    if not history_path.exists():
        return latest
    for event in rows(history_path):
        if event.get("kind") == "pilot_annotation" and event["reviewer_id"] == reviewer_id:
            latest[event["review_id"]] = event
    return latest


def build_real34_review_manifest(*, roster_path: Path = REAL34_ROSTER,
                                 review_path: Path = REAL34_REVIEW,
                                 history_path: Path = REAL34_HISTORY):
    """Freeze a blind 34-file playback queue; never copy reference labels into it."""
    with roster_path.open(encoding="utf-8", newline="") as stream:
        source = list(csv.DictReader(stream))
    if len(source) != 34 or len({r["recording_id"] for r in source}) != 34:
        raise ValueError("Expected 34 distinct real-audio recordings")
    output = []
    for row in source:
        path = (ROOT / row["analysis_wav_repo_relative"]).resolve()
        path.relative_to(ROOT)
        if not path.is_file() or digest(path) != row["analysis_wav_sha256"]:
            raise ValueError(f"Missing or changed review audio: {row['recording_id']}")
        review_id = "R34-" + hashlib.sha256(
            ("real34_blind_v1:" + row["recording_id"] + ":" + row["analysis_wav_sha256"]).encode()
        ).hexdigest()[:10]
        output.append({"schema_version": "1.0", "pilot_id": "real_audio_34_diagnostic_v1",
                       "review_id": review_id, "recording_id": row["recording_id"],
                       "source_id": review_id, "dataset": "user_supplied_real_audio",
                       "audio_path": row["analysis_wav_repo_relative"],
                       "audio_sha256": row["analysis_wav_sha256"],
                       "crop_start_s": 0.0, "crop_end_s": float(row["decoded_duration_s"]),
                       "prediction_status": "withheld_from_review_interface"})
    output.sort(key=lambda item: item["review_id"])
    for order, item in enumerate(output, 1):
        item["pilot_order"] = order
    serialized = "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in output)
    review_path.parent.mkdir(parents=True, exist_ok=True)
    if review_path.exists():
        if review_path.read_text(encoding="utf-8") != serialized:
            raise ValueError("Existing 34-file review queue differs; preserve annotation history")
    else:
        review_path.write_text(serialized, encoding="utf-8")
    history_path.touch(exist_ok=True)
    return {"recordings": len(output), "review_manifest_sha256": digest(review_path),
            "history_path": str(history_path)}


def append_pilot_annotation(review_id: str, reviewer_id: str, main_label: str,
                            secondary_labels: list[str], *,
                            predictions_viewed_before_review: bool = False,
                            pilot_path: Path = PILOT, history_path: Path = HISTORY,
                            sound_intervals: list[dict] | None = None):
    """Append a first listening decision or correction to the existing history."""
    reviewer_id = reviewer_id.strip()
    main_label = main_label.strip()
    if not reviewer_id or len(reviewer_id) > 80:
        raise ValueError("Enter a stable reviewer ID (at most 80 characters)")
    if not main_label or len(main_label) > 80 or "," in main_label:
        raise ValueError("Enter one main sound, or Unknown; put additional sounds separately")
    if main_label.casefold() == "unknown":
        main_label = "Unknown"
    if not isinstance(secondary_labels, list) or any(
            not isinstance(v, str) or not v.strip() or len(v.strip()) > 80 or "," in v
            for v in secondary_labels):
        raise ValueError("Secondary sounds must be a list of nonempty labels")
    if not isinstance(predictions_viewed_before_review, bool):
        raise ValueError("Prediction-view status must be true or false")
    if sound_intervals is not None:
        if not isinstance(sound_intervals, list):
            raise ValueError("Sound intervals must be a list")
        for interval in sound_intervals:
            if not isinstance(interval, dict) or not isinstance(interval.get("label"), str):
                raise ValueError("Each interval needs a sound label")
            if not interval["label"].strip() or len(interval["label"]) > 80:
                raise ValueError("Each interval needs a short sound label")
            if not isinstance(interval.get("start_s"), (int, float)) or not isinstance(interval.get("end_s"), (int, float)):
                raise ValueError("Each interval needs numeric start and end seconds")
    normalized = []
    seen = {main_label.casefold()}
    for value in secondary_labels:
        value = value.strip()
        if value.casefold() == "unknown":
            raise ValueError("Unknown is only a main-label response")
        if value.casefold() not in seen:
            normalized.append(value)
            seen.add(value.casefold())
    selected = {item["review_id"]: item for item in rows(pilot_path)}
    if review_id not in selected:
        raise ValueError("Review ID is outside the selected listening cohort")
    item = selected[review_id]
    if sound_intervals is not None and any(
            not (0 <= interval["start_s"] < interval["end_s"] <= item["crop_end_s"] - item["crop_start_s"] + 0.01)
            for interval in sound_intervals):
        raise ValueError("Sound intervals must be inside the reviewed audio")
    with _WRITE_LOCK:
        previous = pilot_latest(reviewer_id, history_path).get(review_id)
        event = {"schema_version": "1.0", "pilot_id": item.get("pilot_id", PILOT_ID),
                 "kind": "pilot_annotation", "event_id": None,
                 "review_id": review_id, "recording_id": item["recording_id"],
                 "source_id": item["source_id"], "reviewer_id": reviewer_id,
                 "created_at_utc": datetime.now(timezone.utc).isoformat(),
                 "main_label": main_label, "secondary_labels": normalized,
                 "revision": previous["revision"] + 1 if previous else 1,
                 "supersedes_event_id": previous["event_id"] if previous else None,
                 "predictions_viewed_before_review": predictions_viewed_before_review,
                 "source": "human_listening", "annotation_status": "single_reviewer_unverified"}
        if sound_intervals is not None:
            event["sound_intervals"] = sound_intervals
        event["event_id"] = hashlib.sha256(json.dumps(event, sort_keys=True).encode()).hexdigest()[:24]
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
    return event


def pilot_progress(reviewer_id: str, *, pilot_path: Path = PILOT, history_path: Path = HISTORY):
    items = rows(pilot_path)
    latest = pilot_latest(reviewer_id.strip(), history_path)
    completed = [item for item in items if item["review_id"] in latest]
    pending = [item for item in items if item["review_id"] not in latest]
    return {"total": len(items), "completed": len(completed), "pending": len(pending),
            "next_review_id": pending[0]["review_id"] if pending else None,
            "completed_items": completed, "pending_items": pending}


def pilot_export_rows(reviewer_id: str, *, pilot_path: Path = PILOT,
                      history_path: Path = HISTORY):
    latest = pilot_latest(reviewer_id.strip(), history_path)
    output = []
    for item in rows(pilot_path):
        event = latest.get(item["review_id"])
        if event is None:
            continue
        output.append({**item, "reviewer_id": event["reviewer_id"],
                       "created_at_utc": event["created_at_utc"],
                       "main_label": event["main_label"],
                       "secondary_labels": event["secondary_labels"],
                       "label_provenance_event_id": event["event_id"],
                       "revision": event["revision"],
                       "predictions_viewed_before_review": event["predictions_viewed_before_review"],
                       "annotation_status": ("real34_single_review_unverified" if item.get("pilot_id") == "real_audio_34_diagnostic_v1"
                                             else "pilot_single_review_unverified"),
                       "final_labels": None})
        if "sound_intervals" in event:
            output[-1]["sound_intervals"] = event["sound_intervals"]
    return output


def taxonomy_rows():
    with (ROOT / "data/taxonomy/quantasound_taxonomy.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def taxonomy_name_index():
    """Use the exact conservative free-text mapping used by pilot comparison."""
    taxonomy = taxonomy_rows()
    names = {}
    ambiguous = set()
    for row in taxonomy:
        for name in (row["display_name"], row["display_name"].split(",")[0]):
            key = name.casefold().strip()
            if key in names and names[key] != row["class_id"]:
                ambiguous.add(key)
            else:
                names[key] = row["class_id"]
    for key in ambiguous:
        names.pop(key, None)
    aliases = {"keyboard": "Computer keyboard", "typing": "Computer keyboard",
               "scream": "Screaming", "horn": "Vehicle horn, car horn, honking",
               "vacuum": "Vacuum cleaner", "bird": "Bird vocalization, bird call, bird song"}
    for alias, canonical in aliases.items():
        match = next((row["class_id"] for row in taxonomy
                      if row["display_name"] == canonical), None)
        if match:
            names[alias] = match
    return names


def suggest_taxonomy_classes(wording: str, limit: int = 6):
    """Lexical suggestions only; never create a clarification decision."""
    stop = {"a", "an", "the", "and", "or", "in", "of", "low", "loud", "slow",
            "multiple", "echoed", "running", "machine", "machinery"}
    tokens = set(re.findall(r"[a-z0-9]+", wording.casefold())) - stop
    ranked = []
    for row in taxonomy_rows():
        name = row["display_name"].casefold()
        name_tokens = set(re.findall(r"[a-z0-9]+", name))
        shared = tokens & name_tokens
        prefix_matches = {token for token in tokens - shared if len(token) >= 5
                          and any(len(candidate) >= 5 and token[:5] == candidate[:5]
                                  for candidate in name_tokens)}
        if shared or prefix_matches:
            ranked.append((len(shared) * 2 + len(prefix_matches), len(shared),
                           row["display_name"], row))
    ranked.sort(key=lambda value: (-value[0], -value[1], len(value[2]), value[2]))
    return [row for _, _, _, row in ranked[:limit]]


def build_clarification_queue(reviewer_id: str, *, queue_path: Path = CLARIFICATION_QUEUE,
                              pilot_path: Path = PILOT, history_path: Path = HISTORY):
    """Freeze original wording and audio references without touching annotations."""
    reviewer_id = reviewer_id.strip()
    if not reviewer_id:
        raise ValueError("Reviewer ID is required")
    pilot_items = rows(pilot_path)
    annotations = pilot_export_rows(reviewer_id, pilot_path=pilot_path,
                                    history_path=history_path)
    if len(pilot_items) != 50 or len(annotations) != 50:
        raise ValueError("Clarification requires all 50 original pilot annotations")
    names = taxonomy_name_index()
    selected = [item for item in annotations if item["main_label"] != "Unknown"
                and names.get(item["main_label"].casefold().strip()) is None]
    if len(selected) != 22:
        raise ValueError(f"Expected the completed pilot's 22 unmapped main labels; found {len(selected)}")
    queue = [{"schema_version": "1.0", "clarification_id": f"{PILOT_ID}:main:{item['review_id']}",
              "queue_order": index + 1, "pilot_id": PILOT_ID,
              "reviewer_id": reviewer_id, "review_id": item["review_id"],
              "recording_id": item["recording_id"], "source_id": item["source_id"],
              "audio_path": item["audio_path"], "audio_sha256": item["audio_sha256"],
              "crop_start_s": item["crop_start_s"], "crop_end_s": item["crop_end_s"],
              "original_main_label": item["main_label"],
              "original_secondary_labels": item["secondary_labels"],
              "original_annotation_event_id": item["label_provenance_event_id"],
              "original_annotation_created_at_utc": item["created_at_utc"],
              "annotation_history_sha256_at_creation": digest(history_path),
              "taxonomy_sha256_at_creation": digest(ROOT / "data/taxonomy/quantasound_taxonomy.csv")}
             for index, item in enumerate(selected)]
    serialized = "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
                         for item in queue)
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    if queue_path.exists():
        if queue_path.read_text(encoding="utf-8") != serialized:
            raise ValueError("Existing clarification queue differs; do not replace its audit trail")
    else:
        queue_path.write_text(serialized, encoding="utf-8")
    return {"reviewer_id": reviewer_id, "items": len(queue),
            "queue_sha256": digest(queue_path), "history_sha256": digest(history_path),
            "clarification_history_path": str(CLARIFICATION_HISTORY)}


def clarification_latest(reviewer_id: str, history_path: Path = CLARIFICATION_HISTORY):
    result = {}
    if history_path.exists():
        for event in rows(history_path):
            if event.get("kind") == "pilot_label_clarification" and event["reviewer_id"] == reviewer_id:
                result[event["clarification_id"]] = event
    return result


def clarification_progress(reviewer_id: str, *, queue_path: Path = CLARIFICATION_QUEUE,
                           history_path: Path = CLARIFICATION_HISTORY):
    queue = rows(queue_path)
    latest = clarification_latest(reviewer_id.strip(), history_path)
    pending = [item for item in queue if item["clarification_id"] not in latest]
    return {"total": len(queue), "completed": len(queue) - len(pending),
            "pending": len(pending), "next_clarification_id": pending[0]["clarification_id"] if pending else None}


def append_clarification(clarification_id: str, reviewer_id: str, decision: str,
                         *, class_id: str | None = None, proposed_label: str = "",
                         notes: str = "", predictions_viewed_before_decision: bool = False,
                         queue_path: Path = CLARIFICATION_QUEUE,
                         history_path: Path = CLARIFICATION_HISTORY):
    reviewer_id = reviewer_id.strip()
    queue = {item["clarification_id"]: item for item in rows(queue_path)}
    if clarification_id not in queue or queue[clarification_id]["reviewer_id"] != reviewer_id:
        raise ValueError("Clarification ID or reviewer is not in the frozen queue")
    if decision not in {"matched", "unresolved", "excluded"}:
        raise ValueError("Choose matched, unresolved or excluded")
    if not isinstance(predictions_viewed_before_decision, bool):
        raise ValueError("Prediction-view status must be true or false")
    proposed_label = proposed_label.strip()
    notes = notes.strip()
    if len(proposed_label) > 100 or len(notes) > 1000:
        raise ValueError("Proposed label or notes are too long")
    class_by_id = {row["class_id"]: row["display_name"] for row in taxonomy_rows()}
    if decision == "matched":
        if class_id not in class_by_id:
            raise ValueError("A matched decision needs one existing taxonomy class ID")
        if proposed_label:
            raise ValueError("Use unresolved to propose a class outside the taxonomy")
    elif class_id is not None:
        raise ValueError("Only a matched decision can have a class ID")
    if decision == "excluded" and not notes:
        raise ValueError("Explain why this recording should be excluded from mapping")
    item = queue[clarification_id]
    with _WRITE_LOCK:
        previous = clarification_latest(reviewer_id, history_path).get(clarification_id)
        event = {"schema_version": "1.0", "kind": "pilot_label_clarification",
                 "event_id": None, "clarification_id": clarification_id,
                 "review_id": item["review_id"], "recording_id": item["recording_id"],
                 "reviewer_id": reviewer_id, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                 "original_annotation_event_id": item["original_annotation_event_id"],
                 "original_main_label": item["original_main_label"], "decision": decision,
                 "class_id": class_id, "class_name": class_by_id[class_id] if class_id else None,
                 "proposed_label": proposed_label or None, "notes": notes,
                 "predictions_viewed_before_decision": predictions_viewed_before_decision,
                 "revision": previous["revision"] + 1 if previous else 1,
                 "supersedes_event_id": previous["event_id"] if previous else None,
                 "source": "human_clarification"}
        event["event_id"] = hashlib.sha256(json.dumps(event, sort_keys=True).encode()).hexdigest()[:24]
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
    return event


def clarification_report_rows(reviewer_id: str, *, queue_path: Path = CLARIFICATION_QUEUE,
                              history_path: Path = CLARIFICATION_HISTORY):
    latest = clarification_latest(reviewer_id.strip(), history_path)
    return [{**item, "decision": event["decision"] if event else "pending",
             "class_id": event["class_id"] if event else None,
             "class_name": event["class_name"] if event else None,
             "proposed_label": event["proposed_label"] if event else None,
             "notes": event["notes"] if event else None,
             "clarification_event_id": event["event_id"] if event else None,
             "clarification_revision": event["revision"] if event else None,
             "clarified_at_utc": event["created_at_utc"] if event else None}
            for item in rows(queue_path)
            for event in [latest.get(item["clarification_id"])]]
