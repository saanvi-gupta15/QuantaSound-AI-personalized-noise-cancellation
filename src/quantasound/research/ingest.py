"""Metadata-only conversion of existing source manifests to research_clip_v1.

Input sources may have repeated experiment rows. Original IDs are deduplicated,
and the already frozen uploader grouping supplies the research split. No audio
is downloaded, decoded, changed, or copied.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .records import audit_records, read_jsonl


def _source_id(value: str) -> str:
    source = value.strip().casefold()
    if not source.startswith("freesound:"):
        raise ValueError(f"Not a Freesound source: {value}")
    return source


def build_local_manifest(repo: Path, output: Path) -> dict[str, Any]:
    repo = repo.resolve()
    sources = [repo / "data/manifests/esc50_source_recordings.jsonl",
               repo / "data/manifests/fsd50k_focus.jsonl",
               repo / "data/manifests/three_sound_experiment.jsonl"]
    split_path = repo / "data/manifests/eleven_class_uploader_grouped_v1.jsonl"
    assigned: dict[str, tuple[str, str]] = {}
    for row in read_jsonl(split_path):
        source = _source_id(row["source_id"])
        assignment = (row["split"], row["group_id"].casefold())
        if source in assigned and assigned[source] != assignment:
            raise ValueError(f"Source has conflicting uploader assignment: {source}")
        assigned[source] = assignment

    merged: dict[str, dict[str, Any]] = {}
    skipped_user_diagnostics = 0
    for manifest in sources:
        for row in read_jsonl(manifest):
            if not str(row.get("source_id", "")).casefold().startswith("freesound:"):
                skipped_user_diagnostics += 1
                continue
            source = _source_id(row["source_id"])
            if source not in assigned:
                raise ValueError(f"Source absent from frozen split: {source}")
            split, group = assigned[source]
            rid = row["recording_id"]
            absolute_audio = (manifest.parent / row["audio_uri"]).resolve()
            try:
                relative_audio = absolute_audio.relative_to(repo).as_posix()
            except ValueError as error:
                raise ValueError(f"Audio path escapes repository: {absolute_audio}") from error
            if rid not in merged:
                merged[rid] = {
                    "schema_version": "research_clip_v1", "recording_id": rid,
                    "source_id": source, "identity_group": group, "dataset": row["dataset"],
                    "split": split, "legacy_split": row.get("split"),
                    "audio_uri": relative_audio, "sample_rate": int(row["sample_rate"]),
                    "duration_s": float(row["duration_s"]), "license": row["license"],
                    "sha256": row.get("sha256"), "label_evidence": [], "events": [],
                    "mixture_sources": [], "stems": [],
                    "official_fold": rid.split(":", 1)[-1].split("-", 1)[0] if row["dataset"] == "ESC-50" else None,
                    "provenance_manifests": [],
                }
            current = merged[rid]
            for key, expected in (("source_id", source), ("identity_group", group),
                                  ("dataset", row["dataset"]), ("split", split),
                                  ("audio_uri", relative_audio)):
                if current[key] != expected:
                    raise ValueError(f"Duplicate recording has conflicting {key}: {rid}")
            if current["license"] != row["license"]:
                raise ValueError(f"Duplicate recording has conflicting license: {rid}")
            if current["sha256"] and row.get("sha256") and current["sha256"] != row["sha256"]:
                raise ValueError(f"Duplicate recording has conflicting hash: {rid}")
            if current["sha256"] is None:
                current["sha256"] = row.get("sha256")
            source_manifest = manifest.relative_to(repo).as_posix()
            if source_manifest not in current["provenance_manifests"]:
                current["provenance_manifests"].append(source_manifest)
            known_labels = {item["class_id"] for item in current["label_evidence"]}
            for class_id in row.get("labels", []):
                if class_id not in known_labels:
                    current["label_evidence"].append({
                        "class_id": class_id, "state": "weak_present", "scope": "source_clip",
                        "provenance": row.get("label_source") or source_manifest,
                    })
                    known_labels.add(class_id)

    records = [merged[rid] for rid in sorted(merged)]
    report = audit_records(records)
    report.update({"source_manifests": [p.relative_to(repo).as_posix() for p in sources],
                   "frozen_split_manifest": split_path.relative_to(repo).as_posix(),
                   "skipped_non_freesound_diagnostic_rows": skipped_user_diagnostics,
                   "label_policy": "Only weak source-clip positives imported; no inferred negatives or exact-crop labels"})
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(output)
    report_path = output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
