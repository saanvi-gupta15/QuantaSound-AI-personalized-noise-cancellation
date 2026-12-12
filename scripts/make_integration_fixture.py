"""Create a license-free, controlled two-source audio fixture for team APIs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from src.quantasound.data import mix_sources_at_snr


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tests/fixtures"


def main() -> None:
    rate = 16000
    time = np.arange(4 * rate, dtype=np.float32) / rate
    desired = (0.1 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    unwanted = (0.1 * np.sin(2 * np.pi * 500 * time)).astype(np.float32)
    mixture, stems = mix_sources_at_snr([desired, unwanted], [0.0])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = {"mixture": mixture, "desired_stem": stems[0],
             "unwanted_stem": stems[1], "correlated_reference": stems[1].copy()}
    hashes = {}
    for name, samples in files.items():
        path = OUTPUT / f"{name}.wav"
        wavfile.write(path, rate, samples.astype(np.float32))
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "1.0", "audio_id": "synthetic_two_tone_001",
        "sample_rate": rate, "channels": 1, "samples": len(time),
        "duration_s": 4.0, "scaling": "float32_unit_range",
        "mode": "controlled_reference", "split": "fixture",
        "taxonomy_version": "audioset-527",
        "artifact_uri": "mixture.wav",
        "source_description": "Generated 220 Hz desired and 500 Hz unwanted tones. These are signal-processing fixtures, not real labeled sound events.",
        "sources": [
            {"source_id": "src_desired", "class_id": None,
             "stem_uri": "desired_stem.wav", "reference_uri": None,
             "gain": 1.0, "delay_samples": 0},
            {"source_id": "src_unwanted", "class_id": None,
             "stem_uri": "unwanted_stem.wav", "reference_uri": "correlated_reference.wav",
             "gain": 1.0, "delay_samples": 0},
        ],
        "sha256": hashes,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                          encoding="utf-8")
    print(OUTPUT / "manifest.json")


if __name__ == "__main__":
    main()
