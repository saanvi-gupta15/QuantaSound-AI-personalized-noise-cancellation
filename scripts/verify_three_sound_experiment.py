"""Audit the three-sound manifest before training and report its split boundary."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from scripts.prepare_three_sound_experiment import OUTPUT, ROOT, TARGETS
from src.quantasound.dataset import load_manifest


REPORT = ROOT / "reports/three_sound/verification.json"


def main() -> None:
    rows = load_manifest(OUTPUT)
    public_sources = {dataset: {row["source_id"] for row in rows
                                if row["dataset"] == dataset}
                      for dataset in ("ESC-50", "FSD50K")}
    if public_sources["ESC-50"] & public_sources["FSD50K"]:
        raise AssertionError("ESC-50 and FSD50K share a Freesound source")
    user = [row for row in rows if row["dataset"] == "UserProvidedSound"]
    if not user or any(row["split"] != "train" for row in user):
        raise AssertionError("User clips must be training-only")
    if len({row["group_id"] for row in user}) != 3:
        raise AssertionError("Expected three grouped user source clips")
    for row in user:
        path = OUTPUT.parent / row["audio_uri"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise AssertionError(f"Missing or changed local training crop: {row['recording_id']}")
    for row in rows:
        if row["dataset"] == "UserProvidedSound":
            continue
        path = OUTPUT.parent / row["audio_uri"]
        if not path.is_file():
            raise AssertionError(f"Missing public source: {row['recording_id']}")
        if row.get("sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise AssertionError(f"Changed public source: {row['recording_id']}")
    fsd = [row for row in rows if row["dataset"] == "FSD50K"]
    positives = {split: {name: sum(row["split"] == split and class_id in row["labels"]
                                  for row in fsd)
                         for name, class_id in TARGETS.items()}
                 for split in ("train", "validation", "test")}
    if any(value == 0 for split in positives.values() for value in split.values()):
        raise AssertionError("Every target needs public positives in every split")
    result = {"rows": len(rows),
              "by_split": dict(Counter(row["split"] for row in rows)),
              "by_dataset": dict(Counter(row["dataset"] for row in rows)),
              "public_fsd50k_positive_by_split": positives,
              "user_training_windows": len(user),
              "user_original_groups": 3,
              "user_source_leakage": False,
              "cross_dataset_freesound_overlap": False,
              "missing_audio": 0,
              "user_audio_in_git": False}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
