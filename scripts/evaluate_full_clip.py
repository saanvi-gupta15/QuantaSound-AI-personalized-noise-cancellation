"""Run the same whole-recording mixed-sound scan shown in the app."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.evaluate_microphone_audio import read_packet
from src.quantasound.experimental_detector import (load_experimental_detector,
                                                  scan_experimental_sounds)
from src.quantasound.full_clip_scan import compare_user_labels
from src.quantasound.service import scan_sound_context


ROOT = Path(__file__).resolve().parents[1]
CNN = ROOT / "models/experimental/three_sound_cnn.pt"
RF = ROOT / "models/experimental/three_sound_rf.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "artifacts/full_clip_scan/review.json")
    parser.add_argument("--expected", action="append", default=[])
    parser.add_argument("--profile", choices=["broad", "focused"], default="broad")
    parser.add_argument("--legacy-three-sound-comparison", action="store_true")
    args = parser.parse_args()
    packet, source = read_packet(args.audio)
    full = scan_sound_context(packet, args.profile)
    legacy = None
    if args.legacy_three_sound_comparison and CNN.is_file() and RF.is_file():
        bundle = load_experimental_detector(CNN, RF)
        legacy = scan_experimental_sounds(packet.samples, packet.sample_rate, bundle)
    user_comparison = (compare_user_labels(full, ", ".join(args.expected))
                       if args.expected else None)
    report = {"audio_id": packet.audio_id, "source": source,
              "sample_rate": packet.sample_rate, "channels": packet.channels,
              "expected_descriptions": args.expected,
              "user_sound_comparison": user_comparison,
              "legacy_three_sound_comparison": legacy, **full}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"duration_s": full["duration_s"],
                      "window_count": full["window_count"],
                      "scanned_sounds": full["unique_scanned_class_count"],
                      "detected_sounds": full["detected_sounds"],
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
