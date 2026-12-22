"""Write Rayna's sound-context JSON from a WAV recording."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from src.quantasound.inference import load_model, predict_for_processing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Input WAV recording")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path")
    parser.add_argument("--audio-id", type=str, help="Stable caller-supplied recording ID")
    parser.add_argument("--model", choices=["deployed", "eleven", "eleven-retuned"],
                        default="deployed", help="Checkpoint to report; eleven-class models are research candidates")
    args = parser.parse_args()
    rate, audio = wavfile.read(args.audio)
    if np.issubdtype(audio.dtype, np.integer):
        scale = max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
        audio = audio.astype(np.float32) / scale
    else:
        audio = audio.astype(np.float32)
    root = Path(__file__).resolve().parents[1]
    if args.model == "deployed":
        bundle = None
    else:
        checkpoint = root / ("models/experimental/eleven_class_cnn.pt" if args.model == "eleven"
                             else "models/experimental/eleven_class_cnn_validation_retuned.pt")
        taxonomy = root / "data/taxonomy/eleven_class_taxonomy_v1.csv"
        bundle = load_model(checkpoint, taxonomy, "cpu")
    result = predict_for_processing(audio, int(rate), args.audio_id, model_bundle=bundle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "noise_type": result["noise_type"],
                      "detected_sounds": result["detected_sounds"], "status": result["status"]},
                     indent=2))


if __name__ == "__main__":
    main()
