"""Prepare Train, Siren, and Screaming clips for a separate recognition model.

Only the user-provided clips enter the training split. Public FSD50K examples
keep their official split, and ESC-50 source groups keep their existing split.
Audio files stay in ignored data/raw/; only provenance manifests are tracked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.io import wavfile

import scripts.prepare_fsd50k_focus as fsd
from scripts.evaluate_microphone_audio import read_packet
from src.quantasound.dataset import load_manifest
from src.quantasound.features import resample_mono


ROOT = Path(__file__).resolve().parents[1]
ESC = ROOT / "data/manifests/esc50_experiment.jsonl"
EXISTING_FSD = ROOT / "data/manifests/fsd50k_focus.jsonl"
OUTPUT = ROOT / "data/manifests/three_sound_experiment.jsonl"
SUMMARY = ROOT / "reports/three_sound/selection.json"
USER_AUDIO = ROOT / "data/raw/user_three_sound"
TARGETS = {"Train": "/m/07jdr", "Siren": "/m/03kmc9",
           "Screaming": "/m/03qc9zr"}
USER_FILENAMES = {
    "Train": "sachintempini-the-train-is-leaving-293919.mp3",
    "Siren": "freesound_community-siren-alarm-96503.mp3",
    "Screaming": "phobiix-frantic-screaming-213549.mp3",
}


def window_starts(duration_s: float, window_s: float = 4.0,
                  step_s: float = 2.0) -> list[float]:
    last = max(0.0, duration_s - window_s)
    starts = np.arange(0.0, last + 1e-9, step_s).tolist()
    if not starts or last - starts[-1] > 0.1:
        starts.append(last)
    return starts


def user_rows(user_files: dict[str, Path]) -> list[dict]:
    USER_AUDIO.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, path in user_files.items():
        if not path.is_file():
            raise FileNotFoundError(f"User-provided training clip is missing: {path}")
        packet, source = read_packet(path)
        audio = resample_mono(packet.samples, packet.sample_rate)
        digest = source["source_sha256"]
        for index, start in enumerate(window_starts(len(audio) / 16000)):
            first = round(start * 16000)
            crop = audio[first:first + 4 * 16000]
            destination = USER_AUDIO / f"{digest[:16]}_{index:02d}.wav"
            wavfile.write(destination, 16000, crop.astype(np.float32))
            rows.append({
                "recording_id": f"UserProvided:{digest[:16]}:{index:02d}",
                "group_id": f"UserProvided:{digest}",
                "dataset": "UserProvidedSound", "dataset_version": "1",
                "source_id": f"UserProvided:{digest}",
                "audio_uri": Path(os.path.relpath(destination, OUTPUT.parent)).as_posix(),
                "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "source_sha256": digest,
                "sample_rate": 16000, "channels": 1,
                "duration_s": len(crop) / 16000,
                "source_crop_start_s": start,
                "labels": [TARGETS[name]], "observed_labels": [TARGETS[name]],
                "label_completeness": "weak",
                "label_source": "User-provided filename and sound description; other sounds unreviewed",
                "license": "Local training only; redistribution rights unverified",
                "attribution": path.stem,
                "split": "train",
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, default=Path.home() / "Downloads",
                        help="Directory holding the three supplied MP3 files")
    args = parser.parse_args()
    user_files = {name: args.audio_dir / filename
                  for name, filename in USER_FILENAMES.items()}
    esc = [row for row in load_manifest(ESC) if row["dataset"] == "ESC-50"]
    old_fsd = load_manifest(EXISTING_FSD)
    esc_source_ids = {row["source_id"].split(":", 1)[1] for row in esc}
    existing_ids = {row["source_id"].split(":", 1)[1] for row in old_fsd}
    csv_rows, clip_info = fsd.metadata()
    # Recompute all selected labels, including Screaming, for existing clips.
    fsd.TARGETS = {**fsd.TARGETS, **TARGETS}
    selected = []
    for split, candidates in csv_rows.items():
        part = "eval" if split == "test" else "dev"
        for row in candidates:
            source_id = row["fname"]
            if source_id not in existing_ids and not (set(row["mids"].split(",")) & set(TARGETS.values())):
                continue
            if fsd.eligible(row, split, clip_info[part], esc_source_ids):
                selected.append((split, row, clip_info[part]))
    selected.sort(key=lambda item: (item[0], item[1]["fname"]))
    fsd_rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = {pool.submit(fsd.download_one, split, row, info): row["fname"]
                for split, row, info in selected}
        for index, future in enumerate(as_completed(jobs), 1):
            fsd_rows.append(future.result())
            if index % 100 == 0:
                print(f"Prepared public clips: {index}/{len(jobs)}", flush=True)
    fsd_rows.sort(key=lambda row: (row["split"], row["recording_id"]))
    if {row["source_id"].split(":", 1)[1] for row in fsd_rows} & esc_source_ids:
        raise ValueError("FSD50K source overlaps ESC-50")
    local_rows = user_rows(user_files)
    experiment = esc + fsd_rows + local_rows
    OUTPUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in experiment),
                      encoding="utf-8")
    load_manifest(OUTPUT)
    counts = {split: {name: sum(row["split"] == split and class_id in row["labels"]
                               for row in fsd_rows)
                      for name, class_id in TARGETS.items()}
              for split in ("train", "validation", "test")}
    summary = {"targets": TARGETS, "public_fsd50k_positive_by_split": counts,
               "public_fsd50k_clips": len(fsd_rows), "esc50_source_clips": len(esc),
               "user_training_windows": len(local_rows),
               "user_original_groups": len(user_files),
               "user_files_in_train_only": True,
               "public_splits_preserved": True,
               "esc50_source_overlap": False,
               "raw_audio_in_git": False,
               "labels_limitation": "User labels inferred from filenames/description and treated as weak positives; FSD50K development labels may be incomplete."}
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
