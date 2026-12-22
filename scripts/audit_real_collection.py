"""Check the 110-recording plan and report collection readiness without treating slots as data."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "data/manifests/proposals/real_collection_v1/recording_log_110_v1.csv"
PRIVATE_LOG = ROOT / "data/manifests/real_collection_v1/recording_log.csv"
LOG = PRIVATE_LOG if PRIVATE_LOG.is_file() else TEMPLATE
EXPECTED = {"overlap": 80, "single_sound": 20, "quiet_or_unfamiliar": 10}


def audit():
    with LOG.open(encoding="utf-8", newline="") as stream:
        entries = list(csv.DictReader(stream))
    issues = []
    if len(entries) != 110 or len({r["planned_id"] for r in entries}) != 110:
        issues.append("Expected 110 unique planned IDs")
    if Counter(r["planned_subset"] for r in entries) != EXPECTED:
        issues.append("Planned subset counts do not match 80/20/10")
    collected = [r for r in entries if r["collection_status"] == "recorded"]
    training_sources = set()
    experiment = ROOT / "data/manifests/eleven_class_uploader_grouped_v1.jsonl"
    for line in experiment.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["split"] in {"train", "validation"}:
            training_sources.add(record["source_id"].casefold())
    paths = set()
    sessions = set()
    locations = set()
    for row in collected:
        sessions.add(row["session_id"].casefold())
        locations.add(row["location_code"].casefold())
        source_ids = [v.strip().casefold() for v in row["source_ids"].replace(",", ";").split(";") if v.strip()]
        if training_sources.intersection(source_ids):
            issues.append(f"{row['planned_id']}: source overlaps model development")
        required = ("file_name", "session_id", "device_id", "microphone_id", "location_code",
                    "recorded_at_local", "duration_s", "sample_rate_hz", "channels", "audio_sha256",
                    "consent_record_id", "collector_id")
        missing = [field for field in required if not row[field].strip()]
        if missing:
            issues.append(f"{row['planned_id']}: missing {missing}")
            continue
        path = (ROOT / "data/raw/real_collection" / row["file_name"]).resolve()
        if not path.is_relative_to((ROOT / "data/raw/real_collection").resolve()):
            issues.append(f"{row['planned_id']}: path escapes real_collection")
            continue
        if path in paths:
            issues.append(f"{row['planned_id']}: duplicate file path")
        paths.add(path)
        if not path.is_file():
            issues.append(f"{row['planned_id']}: audio missing")
        elif hashlib.sha256(path.read_bytes()).hexdigest().lower() != row["audio_sha256"].lower():
            issues.append(f"{row['planned_id']}: audio hash mismatch")
        if row["privacy_review"] != "cleared":
            issues.append(f"{row['planned_id']}: privacy review pending")
    return {"planned": len(entries), "planned_subsets": dict(Counter(r["planned_subset"] for r in entries)),
            "recorded": len(collected), "distinct_sessions": len(sessions - {""}),
            "distinct_locations": len(locations - {""}), "missing_recordings": 110 - len(collected),
            "ready_for_annotation": len(collected) == 110 and not issues,
            "issues": issues}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
