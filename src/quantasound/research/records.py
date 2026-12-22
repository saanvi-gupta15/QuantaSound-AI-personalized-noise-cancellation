"""Versioned research records and source-safe intake checks.

Weak source tags never imply crop-level truth or absent classes.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator

SPLITS = {"train", "validation", "test", "unassigned"}
LABEL_STATES = {"verified_present", "verified_absent", "weak_present", "uncertain"}
LABEL_SCOPES = {"source_clip", "exact_crop", "event"}


def identity_key(value: str) -> str:
    """Freesound IDs/usernames are normalized; YouTube IDs stay case-sensitive."""
    value = value.strip()
    return value.casefold() if value.lower().startswith("freesound") else value


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected object")
            yield row


def validate_record(row: dict[str, Any]) -> None:
    required = ("schema_version", "recording_id", "source_id", "identity_group", "dataset",
                "split", "audio_uri", "license", "sample_rate", "duration_s", "label_evidence",
                "events", "mixture_sources", "stems")
    missing = [field for field in required if field not in row]
    if missing:
        raise ValueError(f"{row.get('recording_id', '?')}: missing {missing}")
    if row["schema_version"] != "research_clip_v1":
        raise ValueError("Unsupported research record version")
    if any(not isinstance(row[key], str) or not row[key].strip()
           for key in ("recording_id", "source_id", "identity_group", "dataset", "audio_uri", "license")):
        raise ValueError("Required record identifiers, path and license must be non-empty strings")
    if row["split"] not in SPLITS:
        raise ValueError(f"Invalid split: {row['split']}")
    if row["sample_rate"] is None:
        if row["split"] != "unassigned":
            raise ValueError("Unknown sample rate can only remain unassigned")
    elif not isinstance(row["sample_rate"], int) or row["sample_rate"] <= 0:
        raise ValueError("sample_rate must be positive integer or unknown for metadata-only rows")
    if not isinstance(row["duration_s"], (int, float)) or row["duration_s"] <= 0:
        raise ValueError("duration_s must be positive")
    if row.get("sha256") is not None and (not isinstance(row["sha256"], str)
                                          or len(row["sha256"]) != 64
                                          or any(c not in "0123456789abcdefABCDEF" for c in row["sha256"])):
        raise ValueError("sha256 must be a 64-character hex digest")
    for key in ("label_evidence", "events", "mixture_sources", "stems"):
        if not isinstance(row[key], list):
            raise ValueError(f"{key} must be a list")
    observed: set[tuple[str, str]] = set()
    for item in row["label_evidence"]:
        if not isinstance(item, dict) or not item.get("class_id") or item.get("state") not in LABEL_STATES \
                or item.get("scope") not in LABEL_SCOPES or not item.get("provenance"):
            raise ValueError("Invalid label evidence")
        key = (item["class_id"], item["scope"])
        if key in observed:
            raise ValueError(f"Conflicting/duplicate label evidence: {key}")
        observed.add(key)
        if item["state"] == "weak_present" and item["scope"] != "source_clip":
            raise ValueError("Weak source tags cannot become crop or event labels")
    for event in row["events"]:
        if not isinstance(event, dict) or not event.get("class_id") or event.get("status") not in {"verified", "research_estimate"}:
            raise ValueError("Invalid event")
        start, end = event.get("start_s"), event.get("end_s")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)) or not 0 <= start < end <= row["duration_s"] + 1e-6:
            raise ValueError("Event interval outside recording")
    if row["mixture_sources"] and len(row["stems"]) != len(row["mixture_sources"]):
        raise ValueError("Each controlled mixture source requires one aligned stem")
    if row["mixture_sources"]:
        if (not isinstance(row.get("mixture_seed"), int)
                or not row.get("mixture_recipe_version")
                or not isinstance(row.get("mixture_shared_gain"), (int, float))
                or not math.isfinite(row["mixture_shared_gain"])
                or row["mixture_shared_gain"] <= 0):
            raise ValueError("Controlled mixture needs seed, recipe version and shared gain")
    for stem in row["stems"]:
        if not isinstance(stem, dict) or not stem.get("source_id") or not stem.get("audio_uri") \
                or stem.get("origin") not in {"controlled_reference", "separation_estimate"}:
            raise ValueError("Invalid stem reference")
        if row["mixture_sources"] and (stem["origin"] != "controlled_reference"
                                        or not isinstance(stem.get("offset_s"), (int, float))
                                        or stem["offset_s"] < 0
                                        or not isinstance(stem.get("gain"), (int, float))
                                        or not math.isfinite(stem["gain"])
                                        or stem["gain"] < 0):
            raise ValueError("Controlled stem needs offset, gain and reference origin")
    if row["mixture_sources"] and [s["source_id"] for s in row["stems"]] != row["mixture_sources"]:
        raise ValueError("Mixture source and stem order differ")


def audit_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Fail on direct leakage; quarantine uncertain identity from eligible splits."""
    rows = list(records)
    source_splits: dict[str, str] = {}
    group_splits: dict[str, str] = {}
    digest_splits: dict[str, str] = {}
    recording_ids: set[str] = set()
    quarantine: list[str] = []
    by_split = Counter()
    for row in rows:
        validate_record(row)
        rid, split = row["recording_id"], row["split"]
        if rid in recording_ids:
            raise ValueError(f"Duplicate recording ID: {rid}")
        recording_ids.add(rid)
        by_split[split] += 1
        if row["identity_group"].startswith("unknown:") or split == "unassigned":
            quarantine.append(rid)
            if split != "unassigned":
                raise ValueError(f"Unclear identity assigned to split: {rid}")
            continue
        for mapping, key in ((source_splits, identity_key(row["source_id"])),
                             (group_splits, identity_key(row["identity_group"])),
                             (digest_splits, row["sha256"].lower()) if row.get("sha256") else (None, None)):
            if mapping is None:
                continue
            previous = mapping.setdefault(key, split)
            if previous != split:
                raise ValueError(f"Cross-split leakage for {key}: {previous}/{split}")
    for row in rows:
        if row["split"] == "unassigned":
            continue
        for source in row["mixture_sources"]:
            source_split = source_splits.get(identity_key(source))
            if source_split != row["split"]:
                raise ValueError(f"Mixture {row['recording_id']} uses {source} from {source_split}")
    return {"schema_version": "research_audit_v1", "recordings": len(rows),
            "source_count": len(source_splits), "identity_group_count": len(group_splits),
            "by_split": dict(sorted(by_split.items())), "quarantined_recording_ids": sorted(quarantine),
            "source_leakage_count": 0, "group_leakage_count": 0, "hash_leakage_count": 0}


def label_vectors(row: dict[str, Any], class_ids: list[str], *, scope: str,
                  include_weak_training: bool = False) -> tuple[list[float], list[bool]]:
    """Return targets/mask; unknown and uncertain entries stay unobserved.

    Weak source-clip positives can supervise a full-clip MIL objective only when
    explicitly requested. They never count as verified evaluation truth.
    """
    if scope not in {"source_clip", "exact_crop"}:
        raise ValueError("scope must be source_clip or exact_crop")
    index = {class_id: i for i, class_id in enumerate(class_ids)}
    if len(index) != len(class_ids):
        raise ValueError("class_ids must be unique")
    target = [0.0] * len(class_ids)
    mask = [False] * len(class_ids)
    for item in row["label_evidence"]:
        class_id = item["class_id"]
        if class_id not in index or item["scope"] != scope:
            continue
        state = item["state"]
        if state in {"verified_present", "verified_absent"} or (state == "weak_present" and include_weak_training and scope == "source_clip"):
            j = index[class_id]
            target[j] = float(state != "verified_absent")
            mask[j] = True
    return target, mask
