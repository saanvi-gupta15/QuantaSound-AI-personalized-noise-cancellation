"""Write Rayna's sound-context JSON from a WAV recording."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from src.quantasound.inference import predict_for_processing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Input WAV recording")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path")
    parser.add_argument("--audio-id", type=str, help="Stable caller-supplied recording ID")
    args = parser.parse_args()
    rate, audio = wavfile.read(args.audio)
    if np.issubdtype(audio.dtype, np.integer):
        scale = max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
        audio = audio.astype(np.float32) / scale
    else:
        audio = audio.astype(np.float32)
    result = predict_for_processing(audio, int(rate), args.audio_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "noise_type": result["noise_type"],
                      "detected_sounds": result["detected_sounds"], "status": result["status"]},
                     indent=2))


if __name__ == "__main__":
    main()
