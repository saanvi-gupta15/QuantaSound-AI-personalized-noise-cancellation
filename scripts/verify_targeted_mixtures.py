"""Verify every targeted mixture's stems, peak and source-split boundary."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from src.quantasound.dataset import load_manifest


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data/manifests/fsd50k_focus.jsonl"
EXPERIMENT = ROOT / "data/manifests/focus_triplet_experiment.jsonl"
MIXTURES = ROOT / "data/generated/focus_triplets/mixtures.jsonl"
OUTPUT = ROOT / "reports/focused_training/targeted_mixture_verification.json"


def main() -> None:
    sources = {row["recording_id"]: row for row in load_manifest(SOURCES)}
    load_manifest(EXPERIMENT)
    mixtures = load_manifest(MIXTURES)
    if len(mixtures) != 420:
        raise AssertionError(f"Expected 420 targeted mixtures, got {len(mixtures)}")
    max_error = 0.0; max_peak = 0.0
    for row in mixtures:
        selected = [sources[recording_id] for recording_id in row["mixture_sources"]]
        if len(selected) != 3 or any(source["split"] != row["split"] for source in selected):
            raise AssertionError(f"Source leakage or wrong source count: {row['recording_id']}")
        if sorted({label for source in selected for label in source["labels"]}) != row["labels"]:
            raise AssertionError(f"Incorrect labels: {row['recording_id']}")
        rate, mixture = wavfile.read(MIXTURES.parent / row["audio_uri"])
        stems = [wavfile.read(MIXTURES.parent / uri) for uri in row["mixture_stem_uris"]]
        if rate != 16000 or any(stem_rate != rate for stem_rate, _ in stems):
            raise AssertionError(f"Wrong sample rate: {row['recording_id']}")
        reconstructed = np.sum([audio for _, audio in stems], axis=0)
        error = float(np.max(np.abs(mixture - reconstructed)))
        peak = float(np.max(np.abs(mixture)))
        if error > 1e-5 or peak > 1.0001:
            raise AssertionError(f"Mixture/stem or peak check failed: {row['recording_id']}")
        max_error = max(max_error, error)
        max_peak = max(max_peak, peak)
    report = {"mixtures_verified": len(mixtures), "max_reconstruction_error": max_error,
              "max_absolute_peak": max_peak, "source_split_leakage": False,
              "all_labels_match_source_union": True}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
