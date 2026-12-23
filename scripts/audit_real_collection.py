"""Check the 110-recording plan and report collection readiness without treating slots as data."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "data/manifests/proposals/real_collection_v1/recording_log_110_v1.csv"
DESIGN = ROOT / "data/manifests/proposals/real_collection_v1/recording_design_110_v1.csv"
DESIGN_SHA256 = "49d8639995715eae557cd695eb9b14e12348436c152cfff3a1a634050911f276"
PRIVATE_LOG = ROOT / "data/manifests/real_collection_v1/recording_log.csv"
LOG = PRIVATE_LOG if PRIVATE_LOG.is_file() else TEMPLATE
EXPECTED = {"overlap": 80, "single_sound": 20, "quiet_or_unfamiliar": 10}


def known_source_ids():
    """The real test cannot reuse a source from any existing experiment split."""
    source_ids = set()
    for name in ("esc50_source_recordings.jsonl", "fsd50k_focus.jsonl",
                 "eleven_class_uploader_grouped_v1.jsonl", "three_sound_experiment.jsonl"):
        with (ROOT / "data/manifests" / name).open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    source_ids.add(json.loads(line)["source_id"].casefold())
    return source_ids


def audit(log_path: Path = LOG, design_path: Path = DESIGN):
    with log_path.open(encoding="utf-8", newline="") as stream:
        entries = list(csv.DictReader(stream))
    issues = []
    if len(entries) != 110 or len({r["planned_id"] for r in entries}) != 110:
        issues.append("Expected 110 unique planned IDs")
    if Counter(r["planned_subset"] for r in entries) != EXPECTED:
        issues.append("Planned subset counts do not match 80/20/10")
    with design_path.open(encoding="utf-8", newline="") as stream:
        design = list(csv.DictReader(stream))
    # Canonical line endings keep the design hash stable across Windows and Git checkouts.
    design_sha256 = hashlib.sha256(design_path.read_text(encoding="utf-8")
                                   .replace("\r\n", "\n").encode("utf-8")).hexdigest()
    if design_path.resolve() == DESIGN.resolve() and design_sha256 != DESIGN_SHA256:
        issues.append("Frozen prospective design hash changed")
    design_by_id = {row["planned_id"]: row for row in design}
    if len(design) != 110 or len(design_by_id) != 110:
        issues.append("Expected 110 unique prospective design IDs")
    if {row["planned_id"] for row in entries} != set(design_by_id):
        issues.append("Collection log and prospective design IDs differ")
    if Counter((r["planned_subset"], r["intended_source_count"], r["preselected_class_id"],
                r["target_condition"]) for r in design) != {
                    ("overlap", "2", "", "natural_overlap"): 40,
                    ("overlap", "3+", "", "natural_overlap"): 40,
                    ("single_sound", "1", "/m/03kmc9", "single_primary_sound"): 10,
                    ("single_sound", "1", "/m/0912c9", "single_primary_sound"): 10,
                    ("quiet_or_unfamiliar", "0", "", "quiet"): 5,
                    ("quiet_or_unfamiliar", "unknown", "", "unfamiliar_sound"): 5}:
        issues.append("Prospective source-count/class/quiet targets do not match the frozen design")
    for row in entries:
        plan = design_by_id.get(row["planned_id"])
        if plan and (plan["planned_subset"] != row["planned_subset"] or
                     plan["evaluation_split"] != "independent_real_test_v1"):
            issues.append(f"{row['planned_id']}: collection subset or test assignment differs from design")
    collected = [r for r in entries if r["collection_status"] == "recorded"]
    existing_sources = known_source_ids()
    paths = set()
    sessions = set()
    locations = set()
    seen_hashes = set()
    seen_sources = set()
    for row in collected:
        session = row["session_id"].strip().casefold()
        if session and session in sessions:
            issues.append(f"{row['planned_id']}: session reused in the independent test")
        sessions.add(session)
        locations.add(row["location_code"].casefold())
        source_ids = [v.strip().casefold() for v in row["source_ids"].replace(",", ";").split(";") if v.strip()]
        source_ids = [f"freesound:{v}" if v.isdecimal() else v for v in source_ids]
        if existing_sources.intersection(source_ids):
            issues.append(f"{row['planned_id']}: source overlaps an existing experiment")
        if seen_sources.intersection(source_ids):
            issues.append(f"{row['planned_id']}: source reused in the independent test")
        seen_sources.update(source_ids)
        audio_hash = row["audio_sha256"].strip().casefold()
        if audio_hash and audio_hash in seen_hashes:
            issues.append(f"{row['planned_id']}: audio hash duplicates another test recording")
        if audio_hash:
            seen_hashes.add(audio_hash)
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
            "design_path": str(design_path), "design_sha256": design_sha256,
            "prospective_design_rows": len(design),
            "known_existing_source_ids": len(existing_sources),
            "recorded": len(collected), "distinct_sessions": len(sessions - {""}),
            "distinct_locations": len(locations - {""}), "missing_recordings": 110 - len(collected),
            "ready_for_annotation": len(collected) == 110 and not issues,
            "issues": issues}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
