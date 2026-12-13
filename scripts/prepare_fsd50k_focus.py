"""Download a small, auditable FSD50K sound subset; never download model weights.

This targeted experiment complements ESC-50 for sounds in the user recordings.
FSD50K labels are clip-level and its development labels can be incomplete.
Raw audio is kept under ignored data/raw/; the manifest records per-clip rights.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from scipy.io import wavfile

from src.quantasound.features import resample_mono


ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "artifacts/fsd50k_metadata"
RAW = ROOT / "data/raw/fsd50k_focus"
MANIFEST = ROOT / "data/manifests/fsd50k_focus.jsonl"
REPORT = ROOT / "reports/focused_training/fsd50k_selection.json"
REPOSITORY = "https://huggingface.co/datasets/sumin0223/FSD50k/resolve/main"
TARGETS = {
    "Music": "/m/04rlf",
    "Speech": "/m/09x0r",
    "Computer keyboard": "/m/01m2v",
    "Siren": "/m/03kmc9",
    "Train": "/m/07jdr",
    "Cat": "/m/01yrx",
}
QUOTAS = {
    "train": {"Music": 120, "Speech": 100, "Computer keyboard": 90,
              "Siren": 65, "Train": 90, "Cat": 80},
    "validation": {"Music": 20, "Speech": 20, "Computer keyboard": 15,
                   "Siren": 10, "Train": 15, "Cat": 15},
    "test": {"Music": 30, "Speech": 30, "Computer keyboard": 25,
             "Siren": 25, "Train": 25, "Cat": 25},
}


def request_bytes(url: str) -> bytes:
    last_error = None
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            return response.content
        except requests.RequestException as error:
            last_error = error
            time.sleep(attempt + 1)
    raise RuntimeError(f"Could not download {url}") from last_error


def fetch(path: str, destination: Path) -> bytes:
    if destination.is_file() and destination.stat().st_size:
        return destination.read_bytes()
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = request_bytes(f"{REPOSITORY}/{path}")
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(destination)
    return content


def metadata() -> tuple[dict[str, list[dict]], dict[str, dict]]:
    for name in ("dev.csv", "eval.csv", "vocabulary.csv"):
        fetch(f"labels/{name}", META / name)
    for name in ("dev_clips_info_FSD50K.json", "eval_clips_info_FSD50K.json"):
        fetch(f"metadata/{name}", META / name)
    with (META / "dev.csv").open(encoding="utf-8", newline="") as stream:
        dev = list(csv.DictReader(stream))
    with (META / "eval.csv").open(encoding="utf-8", newline="") as stream:
        evaluation = list(csv.DictReader(stream))
    info = {}
    for part in ("dev", "eval"):
        info[part] = json.loads((META / f"{part}_clips_info_FSD50K.json").read_text(encoding="utf-8"))
    return {"train": [row for row in dev if row["split"] == "train"],
            "validation": [row for row in dev if row["split"] == "val"],
            "test": evaluation}, info


def eligible(row: dict, split: str, info: dict, esc_ids: set[str]) -> bool:
    source_id = row["fname"]
    if source_id in esc_ids or source_id not in info:
        return False
    license_url = info[source_id].get("license", "").lower().replace("https:", "http:")
    return ("/publicdomain/zero/" in license_url or
            "/licenses/by/" in license_url)


def selection(rows: dict[str, list[dict]], info: dict[str, dict],
              esc_ids: set[str]) -> dict[str, list[dict]]:
    chosen = {}
    for split, candidates in rows.items():
        part = "eval" if split == "test" else "dev"
        candidates = [row for row in candidates if eligible(row, split, info[part], esc_ids)]
        by_id = {}
        for name, class_id in TARGETS.items():
            matching = [row for row in candidates if class_id in row["mids"].split(",")]
            matching.sort(key=lambda row: hashlib.sha256(
                f"2026-focus:{split}:{row['fname']}".encode()).hexdigest())
            for row in matching[:QUOTAS[split][name]]:
                by_id[row["fname"]] = row
        chosen[split] = sorted(by_id.values(), key=lambda row: row["fname"])
    return chosen


def four_second_crop(audio: np.ndarray, rate: int) -> tuple[np.ndarray, float, float]:
    if np.issubdtype(audio.dtype, np.integer):
        scale = max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
        audio = audio.astype(np.float32) / scale
    samples = resample_mono(audio, rate, 16000)
    duration = len(samples) / 16000
    length = min(len(samples), 4 * 16000)
    if length < 4000:
        raise ValueError("Clip shorter than 0.25 seconds")
    if len(samples) <= length:
        return samples, duration, 0.0
    energy = np.square(samples, dtype=np.float64)
    cumulative = np.concatenate(([0.0], np.cumsum(energy)))
    starts = np.arange(0, len(samples) - length + 1, 16000, dtype=np.int64)
    if starts[-1] != len(samples) - length:
        starts = np.append(starts, len(samples) - length)
    rms_energy = cumulative[starts + length] - cumulative[starts]
    start = int(starts[int(np.argmax(rms_energy))])
    return samples[start:start + length], duration, start / 16000


def download_one(split: str, row: dict, info: dict) -> dict:
    part = "eval" if split == "test" else "dev"
    fname = row["fname"]
    path = RAW / split / f"{fname}.wav"
    source_url = f"{REPOSITORY}/clips/{part}/{fname}.wav"
    if path.is_file():
        rate, audio = wavfile.read(path)
        if rate != 16000 or audio.ndim != 1:
            raise ValueError(f"Cached clip has unexpected audio shape: {path}")
        sidecar = path.with_suffix(".source.json")
        details = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
        original_hash = details.get("source_sha256")
        source_duration = details.get("source_duration_s")
        crop_start = details.get("source_crop_start_s")
    else:
        content = request_bytes(source_url)
        if content[:4] != b"RIFF":
            raise ValueError(f"Invalid source WAV for {fname}")
        original_hash = hashlib.sha256(content).hexdigest()
        rate, audio = wavfile.read(BytesIO(content))
        crop, source_duration, crop_start = four_second_crop(audio, int(rate))
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.wav")
        wavfile.write(temporary, 16000, (np.clip(crop, -1, 1) * 32767).astype(np.int16))
        temporary.replace(path)
        path.with_suffix(".source.json").write_text(json.dumps({
            "source_sha256": original_hash, "source_duration_s": source_duration,
            "source_crop_start_s": crop_start}), encoding="utf-8")
    audio_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    license_url = info[fname]["license"]
    uploader = info[fname].get("uploader", "")
    mids = set(row["mids"].split(","))
    labels = sorted(mids & set(TARGETS.values()))
    return {"recording_id": f"FSD50K:{fname}", "group_id": f"FSD50K:{fname}",
            "dataset": "FSD50K", "dataset_version": "1.0, Hugging Face mirror",
            "source_id": f"Freesound:{fname}",
            "source_url": source_url,
            "audio_uri": Path(os.path.relpath(path, MANIFEST.parent)).as_posix(),
            "sha256": audio_hash, "source_sha256": original_hash,
            "sample_rate": 16000, "channels": 1,
            "duration_s": wavfile.read(path, mmap=True)[1].shape[0] / 16000,
            "source_duration_s": source_duration, "source_crop_start_s": crop_start,
            "labels": labels, "label_completeness": "weak",
            "observed_labels": sorted(TARGETS.values()),
            "label_source": f"FSD50K {part} clip-level multi-label annotation; {split}",
            "license": license_url, "attribution": f"Freesound uploader {uploader}; FSD50K",
            "split": split}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    rows, info = metadata()
    esc_ids = {row["source_id"].split(":", 1)[1] for row in
               (json.loads(line) for line in (ROOT / "data/manifests/esc50_source_recordings.jsonl")
                .read_text(encoding="utf-8").splitlines())}
    selected = selection(rows, info, esc_ids)
    selected_counts = {split: {name: sum(class_id in row["mids"].split(",") for row in split_rows)
                               for name, class_id in TARGETS.items()}
                       for split, split_rows in selected.items()}
    print(json.dumps({"selected": {split: len(value) for split, value in selected.items()},
                      "positive_by_split": selected_counts}), flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(download_one, split, row,
                            info["eval" if split == "test" else "dev"]): (split, row["fname"])
                for split, split_rows in selected.items() for row in split_rows}
        for index, future in enumerate(as_completed(jobs), 1):
            results.append(future.result())
            if index % 50 == 0:
                print(f"Prepared {index}/{len(jobs)} clips", flush=True)
    results.sort(key=lambda row: (row["split"], row["recording_id"]))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results),
                        encoding="utf-8")
    from src.quantasound.dataset import load_manifest
    load_manifest(MANIFEST)
    report = {"source": REPOSITORY, "selection_seed": "2026-focus", "targets": TARGETS,
              "requested_per_class": QUOTAS, "selected_per_class": selected_counts,
              "source_clips": len(results),
              "clips_by_split": dict(Counter(row["split"] for row in results)),
              "licenses": dict(Counter(row["license"] for row in results)),
              "cross_dataset_exclusion": "All ESC-50 Freesound source IDs excluded",
              "selection_policy": "Deterministic per-class subset, CC0/CC BY clips only; FSD50K official dev train/val and uploader-disjoint eval split.",
              "label_limit": "Clip-level weak labels; only six focus classes treated as observed. Missing dev labels may still be incomplete.",
              "crop_policy": "Up to four seconds selected by maximum waveform RMS; original source clips remain at upstream URL.",
              "raw_audio_in_git": False}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"source_clips": len(results), "clips_by_split": report["clips_by_split"],
                      "manifest": str(MANIFEST)}, indent=2))


if __name__ == "__main__":
    main()
