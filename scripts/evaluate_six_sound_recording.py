"""Diagnostic four-second window scan for the six-sound experimental CNN."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_microphone_audio import read_packet
from src.quantasound.features import log_mel_spectrogram
from src.quantasound.model import QuantaSoundCNN


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "artifacts/six_sound_detector/six_sound_cnn.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", action="append", default=[])
    args = parser.parse_args()
    packet, source = read_packet(args.audio)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = QuantaSoundCNN(len(checkpoint["class_ids"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    starts = np.arange(0, max(0, packet.duration_s - 4) + 1e-9, 2.0).tolist()
    final_start = max(0, packet.duration_s - 4)
    if not starts or final_start - starts[-1] > 0.1:
        starts.append(final_start)
    windows = []
    for start in starts:
        first = round(start * packet.sample_rate)
        audio = packet.samples[first:first + 4 * packet.sample_rate]
        feature = log_mel_spectrogram(audio, packet.sample_rate)
        with torch.inference_mode():
            scores = torch.sigmoid(model(feature.unsqueeze(0)))[0].numpy()
        classes = {name: {"score": float(score), "threshold": float(threshold),
                          "detected": bool(score >= threshold)}
                   for name, score, threshold in zip(checkpoint["display_names"], scores,
                                                     checkpoint["thresholds"])}
        windows.append({"start_s": round(start, 3),
                        "end_s": round(min(start + 4, packet.duration_s), 3),
                        "classes": classes,
                        "detected_sounds": [name for name, value in classes.items()
                                            if value["detected"]]})
    report = {"schema_version": "1.0", "source": source,
              "sample_rate": packet.sample_rate, "channels": packet.channels,
              "duration_s": packet.duration_s, "expected_from_user": args.expected,
              "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "windows": windows, "deployed": False,
              "limitations": "Experimental, six classes only; four-second overlapping diagnostic windows are not independent events or a real-time accuracy estimate."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"duration_s": packet.duration_s, "windows": len(windows),
                      "detections_by_class": {name: sum(w["classes"][name]["detected"]
                                                       for w in windows)
                                              for name in checkpoint["display_names"]}}, indent=2))


if __name__ == "__main__":
    main()
