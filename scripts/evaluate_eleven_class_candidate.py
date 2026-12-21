"""Scan existing user recordings as diagnostics for the 11-class candidate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from src.quantasound.full_clip_scan import scan_full_clip
from src.quantasound.inference import load_model, predict_for_processing


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "artifacts/eleven_class_uploader_grouped_v1/quantasound_cnn.pt"
TAXONOMY = ROOT / "data/taxonomy/eleven_class_taxonomy_v1.csv"
BASELINE_MODEL = ROOT / "models/esc50_custom_cnn.pt"
BASELINE_TAXONOMY = ROOT / "data/taxonomy/quantasound_taxonomy.csv"
DEFAULT_FILES = (
    ROOT / "artifacts/microphone_sample/decoded.wav",
    ROOT / "artifacts/microphone_sample/sample_audio1_decoded.wav",
    ROOT / "data/raw/user_three_sound/12a049eebd275acc_00.wav",
    ROOT / "data/raw/user_three_sound/097adf4db132faa5_00.wav",
    ROOT / "data/raw/user_three_sound/32d69ee05a454cb3_00.wav",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "artifacts/eleven_class_uploader_grouped_v1/user_audio_diagnostic.json")
    parser.add_argument("audio", nargs="*", type=Path)
    args = parser.parse_args()
    bundle = load_model(args.model, TAXONOMY, "cpu")
    baseline_bundle = load_model(BASELINE_MODEL, BASELINE_TAXONOMY, "cpu")
    result = {"purpose": "Diagnostic only; no independent event-presence labels or event times",
              "candidate_model": bundle[1]["model_version"],
              "baseline_model": baseline_bundle[1]["model_version"], "clips": []}
    for path in args.audio or DEFAULT_FILES:
        if not path.is_file():
            continue
        rate, samples = wavfile.read(path)
        predictor = lambda segment, sample_rate: predict_for_processing(
            segment, sample_rate, model_bundle=bundle)
        scan = scan_full_clip(np.asarray(samples), int(rate), predictor=predictor)
        baseline_predictor = lambda segment, sample_rate: predict_for_processing(
            segment, sample_rate, model_bundle=baseline_bundle)
        baseline_scan = scan_full_clip(np.asarray(samples), int(rate),
                                       predictor=baseline_predictor)
        result["clips"].append({
            "file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "window_count": scan["window_count"],
            "detected_window_counts": {row["sound"]: row["main_windows"] for row in scan["sounds"]
                                       if row["main_windows"]},
            "baseline_detected_window_counts": {
                row["sound"]: row["main_windows"] for row in baseline_scan["sounds"]
                if row["main_windows"]},
            "peak_scores": {row["sound"]: row["main_peak_score"] for row in scan["sounds"]},
            "windows": [{"start_s": row["start_s"], "end_s": row["end_s"],
                         "detections": row["main_detected_sounds"]} for row in scan["windows"]],
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"clips": len(result["clips"]), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
