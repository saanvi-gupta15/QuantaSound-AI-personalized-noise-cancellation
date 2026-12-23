"""Check the 110-recording plan and report collection readiness without treating slots as data."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import wave
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "data/manifests/proposals/real_collection_v1/recording_log_110_v1.csv"
DESIGN = ROOT / "data/manifests/proposals/real_collection_v1/recording_design_110_v1.csv"
DESIGN_SHA256 = "49d8639995715eae557cd695eb9b14e12348436c152cfff3a1a634050911f276"
PRIVATE_LOG = ROOT / "data/manifests/real_collection_v1/recording_log.csv"
LOG = PRIVATE_LOG if PRIVATE_LOG.is_file() else TEMPLATE
EXPECTED = {"overlap": 80, "single_sound": 20, "quiet_or_unfamiliar": 10}
DEFAULT_AUDIO_ROOT = ROOT / "data/raw/real_collection"


def inspect_pcm_wav(path: Path) -> tuple[dict | None, list[str], list[str]]:
    """Read the complete original PCM WAV without converting or labeling it."""
    issues, warnings = [], []
    try:
        with wave.open(str(path), "rb") as stream:
            rate = stream.getframerate()
            channels = stream.getnchannels()
            width = stream.getsampwidth()
            frames = stream.getnframes()
            if stream.getcomptype() != "NONE":
                issues.append("compressed WAV is not allowed")
            if width not in (2, 3):
                issues.append("original WAV must be 16-bit or 24-bit PCM")
            if channels not in (1, 2):
                issues.append("original WAV must be mono or stereo")
            if rate < 16000 or rate > 96000:
                issues.append("original WAV sample rate must be 16–96 kHz")
            if rate != 48000:
                warnings.append("48 kHz is preferred; log the native device rate")
            duration = frames / rate if rate else 0.0
            if not 9.99 <= duration <= 30.01:
                issues.append("original WAV duration must be 10–30 seconds")
            bytes_per_frame = channels * width
            read_frames = 0
            clipped = 0
            total_samples = 0
            while read_frames < frames:
                requested = min(16000, frames - read_frames)
                block = stream.readframes(requested)
                if len(block) != requested * bytes_per_frame:
                    issues.append("WAV audio payload is truncated")
                    break
                read_frames += requested
                if width == 2:
                    values = np.frombuffer(block, dtype="<i2").astype(np.int32)
                    clipped += int(np.count_nonzero(np.abs(values) >= 32767))
                    total_samples += values.size
                elif width == 3:
                    octets = np.frombuffer(block, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
                    values = octets[:, 0] | (octets[:, 1] << 8) | (octets[:, 2] << 16)
                    values = (values ^ 0x800000) - 0x800000
                    clipped += int(np.count_nonzero(np.abs(values) >= 8388607))
                    total_samples += values.size
            if total_samples and clipped / total_samples > 0.001:
                warnings.append("more than 0.1% of samples are at full scale; check clipping")
            return {"sample_rate_hz": rate, "channels": channels, "bit_depth": width * 8,
                    "duration_s": round(duration, 6), "frames": frames}, issues, warnings
    except (EOFError, OSError, wave.Error, ValueError) as error:
        return None, [f"invalid or unreadable PCM WAV: {error}"], []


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


def audit(log_path: Path = LOG, design_path: Path = DESIGN,
          audio_root: Path = DEFAULT_AUDIO_ROOT):
    with log_path.open(encoding="utf-8", newline="") as stream:
        entries = list(csv.DictReader(stream))
    issues = []
    warnings = []
    valid_recordings = []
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
        row_issues = []
        row_warnings = []
        planned_id = row["planned_id"]
        session = row["session_id"].strip().casefold()
        if session and session in sessions:
            row_issues.append("session reused in the independent test")
        sessions.add(session)
        locations.add(row["location_code"].casefold())
        source_ids = [v.strip().casefold() for v in row["source_ids"].replace(",", ";").split(";") if v.strip()]
        source_ids = [f"freesound:{v}" if v.isdecimal() else v for v in source_ids]
        if existing_sources.intersection(source_ids):
            row_issues.append("source overlaps an existing experiment")
        if seen_sources.intersection(source_ids):
            row_issues.append("source reused in the independent test")
        seen_sources.update(source_ids)
        if not source_ids:
            row_warnings.append("source IDs unknown; independent-source claim needs manual provenance review")
        audio_hash = row["audio_sha256"].strip().casefold()
        if audio_hash and audio_hash in seen_hashes:
            row_issues.append("audio hash duplicates another test recording")
        if audio_hash:
            seen_hashes.add(audio_hash)
        required = ("file_name", "session_id", "device_id", "microphone_id", "location_code",
                    "recorded_at_local", "duration_s", "sample_rate_hz", "channels", "audio_sha256",
                    "consent_record_id", "collector_id")
        missing = [field for field in required if not row[field].strip()]
        if missing:
            row_issues.append(f"missing {missing}")
        if not row["file_name"].strip():
            issues.extend(f"{planned_id}: {message}" for message in row_issues)
            warnings.extend(f"{planned_id}: {message}" for message in row_warnings)
            continue
        if not re.fullmatch(r"[A-Za-z0-9-]+", row["session_id"]) or not re.fullmatch(
                r"[A-Za-z0-9-]+", row["device_id"]):
            row_issues.append("session_id and device_id must use letters, digits or hyphens")
        expected_name = f"{planned_id}_{row['session_id']}_{row['device_id']}.wav"
        if row["file_name"] != expected_name:
            row_issues.append(f"file_name must be {expected_name}")
        try:
            recorded_at = datetime.fromisoformat(row["recorded_at_local"])
            if recorded_at.utcoffset() is None:
                row_issues.append("recorded_at_local needs an ISO 8601 time-zone offset")
        except ValueError:
            row_issues.append("recorded_at_local is not ISO 8601")
        path = (audio_root / row["file_name"]).resolve()
        if not path.is_relative_to(audio_root.resolve()):
            row_issues.append("path escapes real_collection")
            issues.extend(f"{planned_id}: {message}" for message in row_issues)
            warnings.extend(f"{planned_id}: {message}" for message in row_warnings)
            continue
        if path in paths:
            row_issues.append("duplicate file path")
        paths.add(path)
        if not path.is_file():
            row_issues.append("audio missing")
        else:
            if hashlib.sha256(path.read_bytes()).hexdigest().lower() != audio_hash:
                row_issues.append("audio hash mismatch")
            actual, wav_issues, wav_warnings = inspect_pcm_wav(path)
            row_issues.extend(wav_issues)
            row_warnings.extend(wav_warnings)
            if actual:
                for key in ("sample_rate_hz", "channels"):
                    try:
                        if int(row[key]) != actual[key]:
                            row_issues.append(f"logged {key} differs from WAV")
                    except ValueError:
                        row_issues.append(f"logged {key} is not an integer")
                try:
                    if abs(float(row["duration_s"]) - actual["duration_s"]) > 0.02:
                        row_issues.append("logged duration_s differs from WAV")
                except ValueError:
                    row_issues.append("logged duration_s is not numeric")
        if row["privacy_review"] != "cleared":
            row_issues.append("privacy review pending")
        issues.extend(f"{planned_id}: {message}" for message in row_issues)
        warnings.extend(f"{planned_id}: {message}" for message in row_warnings)
        if not row_issues:
            valid_recordings.append(planned_id)
    return {"planned": len(entries), "planned_subsets": dict(Counter(r["planned_subset"] for r in entries)),
            "design_path": str(design_path), "design_sha256": design_sha256,
            "prospective_design_rows": len(design),
            "known_existing_source_ids": len(existing_sources),
            "recorded": len(collected), "distinct_sessions": len(sessions - {""}),
            "distinct_locations": len(locations - {""}), "missing_recordings": 110 - len(collected),
            "validated_recordings": len(valid_recordings), "validated_recording_ids": valid_recordings,
            "ready_for_annotation": len(collected) == 110 and not issues,
            "issues": issues, "warnings": warnings,
            "ground_truth_assigned": False}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
