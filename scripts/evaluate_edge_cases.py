"""Audit silence/unknown behavior and whether the silence gate touches ESC-50."""
from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import numpy as np
from scipy.io import wavfile

from src.quantasound.inference import predict_for_processing


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/esc50_source_recordings.jsonl"
SCHEMA = ROOT / "data/schemas/sound_context.schema.json"
REPORT = ROOT / "reports/esc50/edge_case_review.json"


def main() -> None:
    rng = np.random.default_rng(2026)
    signals = {
        "digital_silence": np.zeros(64000, dtype=np.float32),
        "near_silence": (rng.standard_normal(64000) * 1e-5).astype(np.float32),
        "white_noise_stress": (rng.standard_normal(64000) * 0.1).astype(np.float32),
    }
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    cases = {}
    for name, audio in signals.items():
        result = predict_for_processing(audio, 16000, name)
        jsonschema.validate(result, schema)
        cases[name] = {"input_rms": result["input_rms"],
                       "status": result["status"],
                       "noise_type": result["noise_type"],
                       "detected_sounds": result["detected_sounds"],
                       "automatic_control_allowed": result["automatic_control_allowed"]}
    if any(cases[name]["status"] != "silence" or cases[name]["detected_sounds"]
           for name in ("digital_silence", "near_silence")):
        raise AssertionError("Near-silent input received a sound label")
    if cases["white_noise_stress"]["automatic_control_allowed"]:
        raise AssertionError("A stress signal enabled automatic control")

    minimum_rms = {}
    affected = {split: 0 for split in ("train", "validation", "test")}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rate, samples = wavfile.read(MANIFEST.parent / row["audio_uri"])
        if np.issubdtype(samples.dtype, np.integer):
            scale = max(abs(np.iinfo(samples.dtype).min), np.iinfo(samples.dtype).max)
            samples = samples.astype(np.float32) / scale
        else:
            samples = samples.astype(np.float32)
        if samples.ndim == 2:
            samples = samples.mean(axis=1)
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
        split = row["split"]
        minimum_rms[split] = min(minimum_rms.get(split, float("inf")), rms)
        affected[split] += int(rms < 1e-4)
    report = {
        "silence_gate_rms": 0.0001,
        "cases": cases,
        "minimum_esc50_source_rms_by_split": minimum_rms,
        "esc50_sources_below_gate_by_split": affected,
        "interpretation": "Near silence is safely rejected, while white noise can still be mislabeled as an ESC-50 research candidate. This model has no validated open-set rejection and never enables automatic control.",
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
