"""Scan audio with the optional Train/Siren/Screaming research detector."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.evaluate_microphone_audio import read_packet
from src.quantasound.experimental_detector import (load_experimental_detector,
                                                  scan_experimental_sounds)


ROOT = Path(__file__).resolve().parents[1]
CNN = ROOT / "models/experimental/three_sound_cnn.pt"
RF = ROOT / "models/experimental/three_sound_rf.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--cnn", type=Path, default=CNN)
    parser.add_argument("--rf", type=Path, default=RF)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "artifacts/three_sound_detector/review.json")
    parser.add_argument("--expected", action="append", default=[])
    args = parser.parse_args()
    packet, source = read_packet(args.audio)
    bundle = load_experimental_detector(args.cnn, args.rf)
    scan = scan_experimental_sounds(packet.samples, packet.sample_rate, bundle)
    report = {"schema_version": "1.0", "source": source,
              "duration_s": packet.duration_s, "sample_rate": packet.sample_rate,
              "channels": packet.channels, "expected_descriptions": args.expected,
              "window_duration_s": 4.0, "window_step_s": 2.0,
              **scan,
              "limitations": "Experimental sound recognition only. The three original user MP3 files were in training; their detections are fit checks, not accuracy. Overlapping windows are correlated. Scores are not calibrated probabilities."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"windows": len(scan["windows"]),
                      "detected_sounds": scan["detected_sounds"],
                      "detected_window_counts": scan["detected_window_counts"]},
                     indent=2))


if __name__ == "__main__":
    main()
