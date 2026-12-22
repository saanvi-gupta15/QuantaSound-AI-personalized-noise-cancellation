"""Metadata-only AudioSet CSV adapter; never fetches YouTube media."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterator

from .records import audit_records


def iter_audioset_segments(csv_path: Path, annotated_ids: set[str]) -> Iterator[dict]:
    with csv_path.open(encoding="utf-8", newline="") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = next(csv.reader([line], skipinitialspace=True))
            if len(fields) != 4:
                raise ValueError(f"{csv_path}:{line_number}: expected four AudioSet CSV fields")
            video_id, start_text, end_text, labels_text = (value.strip() for value in fields)
            start, end = float(start_text), float(end_text)
            if not video_id or not 0 <= start < end:
                raise ValueError(f"{csv_path}:{line_number}: invalid source/time")
            labels = [value.strip() for value in labels_text.split(",") if value.strip()]
            unknown = set(labels) - annotated_ids
            if unknown:
                raise ValueError(f"{csv_path}:{line_number}: labels absent from taxonomy: {sorted(unknown)}")
            yield {
                "schema_version": "research_clip_v1",
                "recording_id": f"AudioSet:{video_id}:{round(start * 1000)}-{round(end * 1000)}",
                "source_id": f"youtube:{video_id}",
                "identity_group": f"unknown:youtube_uploader:{video_id}",
                "identity_resolution": "video_only_uploader_unknown",
                "dataset": "AudioSet", "split": "unassigned",
                "published_partition": csv_path.stem,
                "audio_uri": f"youtube-metadata:{video_id}:{start:.3f}-{end:.3f}",
                "audio_available": False, "sample_rate": None, "duration_s": end - start,
                "source_offset_s": start, "license": "AudioSet annotation CC BY 4.0; source video rights unverified",
                "sha256": None,
                "label_evidence": [{"class_id": class_id, "state": "weak_present", "scope": "source_clip",
                                    "provenance": f"AudioSet {csv_path.name} row {line_number}"}
                                   for class_id in labels],
                "events": [], "mixture_sources": [], "stems": [],
            }


def write_audioset_metadata(csv_path: Path, taxonomy_csv: Path, output: Path) -> dict:
    with taxonomy_csv.open(encoding="utf-8", newline="") as stream:
        annotated = {row["class_id"] for row in csv.DictReader(stream)}
    records = list(iter_audioset_segments(csv_path, annotated))
    report = audit_records(records)  # all remain quarantined until global identity assignment
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    temporary.replace(output)
    return report
