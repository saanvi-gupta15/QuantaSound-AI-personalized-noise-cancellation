"""Write Rayna's sound-context JSON from a WAV, MP3, MP4, or M4A recording."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.quantasound.contracts import AudioPacket
from src.quantasound.inference import load_model, predict_for_processing
from src.quantasound.service import predict_sound_context
from scripts.evaluate_microphone_audio import read_packet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Input WAV, MP3, MP4, or M4A recording")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path")
    parser.add_argument("--audio-id", type=str, help="Stable caller-supplied recording ID")
    parser.add_argument("--model", choices=["deployed", "eleven", "eleven-retuned", "broad", "focused"],
                        default="deployed", help="Checkpoint to report; eleven-class models are research candidates")
    args = parser.parse_args()
    packet, _ = read_packet(args.audio)
    if args.audio_id:
        packet = AudioPacket.from_array(packet.samples, packet.sample_rate, packet.source,
                                        args.audio_id, packet.original_sha256)
    if args.model in {"deployed", "broad", "eleven", "focused"}:
        profile = "broad" if args.model in {"deployed", "broad"} else "focused"
        result = predict_sound_context(packet, profile)
    else:
        root = Path(__file__).resolve().parents[1]
        checkpoint = root / "models/experimental/eleven_class_cnn_validation_retuned.pt"
        taxonomy = root / "data/taxonomy/eleven_class_taxonomy_v1.csv"
        bundle = load_model(checkpoint, taxonomy, "cpu")
        result = predict_for_processing(packet.samples, packet.sample_rate,
                                        packet.audio_id, model_bundle=bundle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "noise_type": result["noise_type"],
                      "detected_sounds": result["detected_sounds"], "status": result["status"]},
                     indent=2))


if __name__ == "__main__":
    main()
