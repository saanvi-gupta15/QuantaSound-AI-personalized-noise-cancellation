"""Test the deployed classifier on an external WAV, MP3, MP4, or M4A sample.

Raw audio and this report should stay under ignored artifacts/. Media decoding
uses the optional imageio-ffmpeg package; no model weights are downloaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from src.quantasound.contracts import AudioPacket
from src.quantasound.inference import load_model, predict_for_processing


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models/esc50_custom_cnn.pt"
TAXONOMY = ROOT / "data/taxonomy/quantasound_taxonomy.csv"


def read_packet(path: Path) -> tuple[AudioPacket, dict]:
    content = path.read_bytes()
    source_hash = hashlib.sha256(content).hexdigest()
    if path.suffix.lower() == ".wav":
        packet = AudioPacket.from_wav_bytes(content, "external_microphone")
        return packet, {"source_format": "wav", "source_sha256": source_hash}
    if path.suffix.lower() not in {".mp3", ".mp4", ".m4a"}:
        raise ValueError("Expected WAV, MP3, MP4, or M4A audio")
    try:
        import imageio_ffmpeg
    except ImportError as error:
        raise RuntimeError("MP3/MP4/M4A decoding needs: python -m pip install imageio-ffmpeg") from error
    with tempfile.TemporaryDirectory(prefix="quantasound_media_") as folder:
        decoded = Path(folder) / "decoded.wav"
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        command = [ffmpeg, "-v", "error", "-y", "-i", str(path),
                   "-vn", "-c:a", "pcm_f32le", str(decoded)]
        process = subprocess.run(command, capture_output=True, text=True, check=False)
        if process.returncode or not decoded.is_file():
            raise ValueError(f"Could not decode media audio: {process.stderr[-500:]}")
        rate, samples = wavfile.read(decoded)
        peak = float(np.max(np.abs(samples)))
        clipped_count = int(np.count_nonzero(np.abs(samples) > 1.0))
        # Lossy decoding can overshoot full scale by a few samples. Clip only
        # those samples to satisfy the shared float32 audio contract.
        samples = np.clip(samples, -1.0, 1.0)
        packet = AudioPacket.from_array(samples, int(rate), "external_microphone",
                                        f"external:{source_hash[:16]}", source_hash)
    return packet, {"source_format": path.suffix.lower().lstrip("."),
                    "source_sha256": source_hash,
                    "decoder": f"imageio-ffmpeg {imageio_ffmpeg.__version__}",
                    "decoded_peak_before_clip": peak,
                    "decoded_samples_clipped": clipped_count}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT,
                        help="Team-trained checkpoint to evaluate; default is the deployed model")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "artifacts/microphone_sample/review.json")
    parser.add_argument("--step-s", type=float, default=2.0)
    parser.add_argument("--expected", action="append", default=[],
                        help="Human description of an audible source; repeat as needed")
    parser.add_argument("--focus-class", action="append", default=[],
                        help="Display name whose score should be shown in every window")
    args = parser.parse_args()
    if args.step_s <= 0:
        raise ValueError("Window step must be positive")
    packet, source = read_packet(args.audio)
    bundle = load_model(args.checkpoint, TAXONOMY, "cpu")
    _, checkpoint, taxonomy, _ = bundle
    train_ids = set(checkpoint["trained_class_ids"])
    focus_rows = {}
    for name in args.focus_class:
        index = next((index for index, row in enumerate(taxonomy)
                      if row["display_name"] == name), None)
        if index is None:
            raise ValueError(f"Unknown taxonomy display name: {name}")
        focus_rows[name] = (index, taxonomy[index]["class_id"])
    train_index = next((index for index, row in enumerate(taxonomy)
                        if row["display_name"] == "Train" and row["class_id"] in train_ids), None)
    train_id = taxonomy[train_index]["class_id"] if train_index is not None else None
    threshold = float(checkpoint["thresholds"][train_index]) if train_index is not None else None
    max_start = max(0.0, packet.duration_s - 4.0)
    starts = [float(value) for value in np.arange(0.0, max_start + 1e-9,
                                                 args.step_s)]
    if not starts or max_start - starts[-1] > 0.1:
        starts.append(max_start)
    windows = []
    for start in starts:
        first = int(round(start * packet.sample_rate))
        segment = packet.samples[first:first + 4 * packet.sample_rate]
        result = predict_for_processing(segment, packet.sample_rate,
                                        f"{packet.audio_id}@{start:.2f}s", model_bundle=bundle)
        ranked = sorted(result["probabilities"].items(), key=lambda item: item[1], reverse=True)
        windows.append({"start_s": round(start, 3),
                        "end_s": round(min(start + 4.0, packet.duration_s), 3),
                        "status": result["status"],
                        "detected_sounds": result["detected_sounds"],
                        "top5": [{"class": name, "score": round(score, 6)}
                                 for name, score in ranked[:5]],
                        "train_score": result["probabilities_by_class_id"].get(train_id)
                                       if train_id else None,
                        "train_above_threshold": (result["probabilities_by_class_id"].get(train_id, 0)
                                                  >= threshold) if train_id else None,
                        "focus_scores": {name: {
                            "trained": class_id in train_ids,
                            "score": result["probabilities_by_class_id"].get(class_id),
                            "threshold": float(checkpoint["thresholds"][index])
                                         if class_id in train_ids else None,
                            "above_threshold": (result["probabilities_by_class_id"].get(class_id, 0)
                                                >= float(checkpoint["thresholds"][index]))
                                         if class_id in train_ids else None}
                            for name, (index, class_id) in focus_rows.items()}})
    report = {"schema_version": "1.0", "audio_id": packet.audio_id,
              "source": source, "sample_rate": packet.sample_rate,
              "channels": packet.channels, "duration_s": packet.duration_s,
              "expected_sound_descriptions_from_user": args.expected,
              "focus_classes": args.focus_class,
              "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "trained_classes": len(train_ids), "train_threshold": threshold,
              "window_duration_s": 4.0, "window_step_s": args.step_s,
              "first_window_is_deployed_app_behavior": args.checkpoint.resolve() == CHECKPOINT.resolve(),
              "windows": windows,
              "train_windows_above_threshold": sum(bool(row["train_above_threshold"]) for row in windows),
              "train_peak_score": max((row["train_score"] for row in windows
                                       if row["train_score"] is not None), default=None),
              "limitations": "Diagnostic only. Window labels are research candidates, and user descriptions have no verified event timestamps. Window scanning does not change deployed app behavior. Check trained_classes before interpreting any missing label.",
              "raw_audio_committed_to_git": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("duration_s", "sample_rate", "channels",
                                                 "trained_classes", "train_threshold",
                                                 "train_windows_above_threshold",
                                                 "train_peak_score")}, indent=2))
    print(f"Local report: {args.output}")


if __name__ == "__main__":
    main()
