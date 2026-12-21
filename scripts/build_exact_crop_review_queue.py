"""Create an exact-input human review queue from the Phase 1 source proposal."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/manifests/proposals/phase1_v1/phase1_sources_v1.jsonl"
DEFAULT_OUTPUT = ROOT / "data/manifests/proposals/phase1_v1/phase1_exact_crop_review_queue_v2.csv"
TARGETS = (
    "Speech", "Music", "Siren", "Train", "Computer keyboard", "Cat",
    "Screaming", "Vehicle horn", "Engine", "Rain", "Vacuum cleaner",
)


def build(input_path: Path, output_path: Path) -> int:
    rows: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for line in input_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        source = json.loads(line)
        paths = source.get("audio_paths", [])
        starts = source.get("crop_start_s", [])
        durations = source.get("crop_duration_s", [])
        for index, raw_path in enumerate(paths):
            audio_path = str(Path(raw_path).as_posix())
            identity = (source["global_source_id"], audio_path)
            if identity in seen:
                continue
            seen.add(identity)
            source_start = starts[index] if index < len(starts) else None
            source_duration = durations[index] if index < len(durations) else None
            # ESC-50 rows point to the original five-second file; the classifier
            # deterministically takes its first four seconds. FSD50K paths are
            # already the selected four-second crop.
            exact_start = 0.0
            exact_duration = 4.0
            recording_id = f"{source['dataset']}:{Path(audio_path).name}"
            row: dict[str, object] = {
                "review_id": f"{source['global_source_id']}::{Path(audio_path).name}",
                "recording_id": recording_id,
                "global_source_id": source["global_source_id"],
                "dataset": source["dataset"],
                "existing_split_for_review_only": source["split"],
                "audio_path": audio_path,
                "model_crop_start_s": exact_start,
                "model_crop_duration_s": exact_duration,
                "source_crop_start_s": "" if source_start is None else source_start,
                "source_crop_duration_s": "" if source_duration is None else source_duration,
                "candidate_positive_classes": ";".join(source.get("candidate_positive_classes", [])),
                "reviewer": "",
                "notes": "Listen to the exact model input. Mark every target present, absent, or uncertain.",
            }
            row.update({name: "unknown" for name in TARGETS})
            rows.append(row)

    fieldnames = ["review_id", "recording_id", "global_source_id", "dataset",
                  "existing_split_for_review_only", "audio_path", "model_crop_start_s",
                  "model_crop_duration_s", "source_crop_start_s", "source_crop_duration_s",
                  "candidate_positive_classes", *TARGETS, "reviewer", "notes"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    count = build(args.input, args.output)
    print(json.dumps({"rows": count, "output": str(args.output),
                      "model_crop_duration_s": 4.0,
                      "label_states": ["present", "absent", "uncertain"]}))


if __name__ == "__main__":
    main()
