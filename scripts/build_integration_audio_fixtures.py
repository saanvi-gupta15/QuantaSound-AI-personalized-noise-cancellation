"""Create deterministic signal-only audio fixtures for Rayna's controlled DSP tests.

These tones, chirp and noise have no environmental sound labels and are never
used for classifier training or recognition metrics.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from src.quantasound.data import mix_sources_at_snr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests/fixtures/integration_audio_v1"
RATE = 16000
SAMPLES = 4 * RATE
SEED = 2026


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def write(name: str, audio: np.ndarray) -> dict:
    path = OUT / name
    wavfile.write(path, RATE, np.asarray(audio, dtype=np.float32))
    return {"path": name, "sha256": file_hash(path), "sample_rate": RATE,
            "channels": 1, "sample_count": SAMPLES, "encoding": "IEEE_float32_WAV",
            "peak_abs": float(np.max(np.abs(audio))), "rms": rms(audio)}


def build() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    t = np.arange(SAMPLES, dtype=np.float64) / RATE
    envelope = np.minimum(1.0, np.arange(SAMPLES) / (0.04 * RATE))
    envelope *= np.minimum(1.0, (SAMPLES - 1 - np.arange(SAMPLES)) / (0.04 * RATE))
    desired = (0.22 * np.sin(2 * np.pi * 220 * t) * envelope).astype(np.float32)
    chirp = np.zeros(SAMPLES, dtype=np.float32)
    start = int(.35 * RATE)
    local = t[:SAMPLES-start]
    chirp[start:] = (0.12 * np.sin(2 * np.pi * (330 * local + 430 * local**2 / 8)) * envelope[:SAMPLES-start]).astype(np.float32)
    pulses = np.zeros(SAMPLES, dtype=np.float32)
    for onset in (0.8, 1.9, 3.0):
        first = int(onset * RATE)
        n = min(int(.18 * RATE), SAMPLES-first)
        pulses[first:first+n] += (0.14 * np.sin(2 * np.pi * 720 * t[:n]) * np.hanning(n)).astype(np.float32)
    texture = np.zeros(SAMPLES, dtype=np.float32)
    start_noise = int(.6 * RATE)
    texture[start_noise:] = (0.045 * rng.standard_normal(SAMPLES-start_noise)).astype(np.float32)
    definitions = [
        ("src_00_desired_tone.wav", "synthetic_220hz_tone", 0.0, desired),
        ("src_01_chirp.wav", "synthetic_chirp", .35, chirp),
        ("src_02_pulses.wav", "synthetic_pulses", .8, pulses),
        ("src_03_noise.wav", "synthetic_noise_texture", .6, texture),
    ]
    sources = []
    for name, label, first_offset, audio in definitions:
        sources.append({"source_id": name.removesuffix(".wav"), "descriptive_label": label,
                        "audioset_class_id": None, "onset_s": first_offset,
                        "audio": write(name, audio)})
    examples = []
    for count, snrs in ((2, [5.0]), (3, [5.0, 8.0]), (4, [5.0, 8.0, 12.0])):
        inputs = [item[3] for item in definitions[:count]]
        mixed, stems = mix_sources_at_snr(inputs, snrs)
        peak = float(np.max(np.abs(mixed)))
        shared_gain = min(1.0, 0.9 / peak) if peak else 1.0
        stems = [np.asarray(stem * np.float32(shared_gain), dtype=np.float32) for stem in stems]
        mixture = np.sum(np.stack(stems), axis=0, dtype=np.float32)
        reference = np.sum(np.stack(stems[1:]), axis=0, dtype=np.float32)
        stem_files = [write(f"mix_{count}_stem_{index:02d}.wav", stem)
                      for index, stem in enumerate(stems)]
        mixture_file = write(f"mix_{count}.wav", mixture)
        reference_file = write(f"mix_{count}_unwanted_reference.wav", reference)
        source_metadata = []
        for index, stem in enumerate(stems):
            source_metadata.append({"source_id": sources[index]["source_id"],
                                    "source_wav": sources[index]["audio"]["path"],
                                    "stem_wav": stem_files[index]["path"],
                                    "descriptive_label": sources[index]["descriptive_label"],
                                    "audioset_class_id": None,
                                    "onset_s": sources[index]["onset_s"],
                                    "rms_gain_from_source": rms(stem) / rms(inputs[index])})
        examples.append({"mixture_id": f"controlled_{count}_source_v1", "source_count": count,
                         "sample_rate": RATE, "duration_s": 4.0, "seed": SEED,
                         "snr_db_relative_to_desired": snrs,
                         "shared_peak_safe_gain": shared_gain,
                         "mixture": mixture_file,
                         "desired_stem": stem_files[0],
                         "unwanted_reference": reference_file,
                         "stems": stem_files, "components": source_metadata,
                         "reconstruction_max_abs_error": float(np.max(np.abs(mixture - np.sum(np.stack(stems), axis=0, dtype=np.float32))))})
    manifest = {"schema_version": "1.0", "purpose": "controlled_signal_handoff_only",
                "semantic_sound_labels_verified": False,
                "classifier_training_or_evaluation": False,
                "sample_rate": RATE, "duration_s": 4.0, "seed": SEED,
                "sources": sources, "mixtures": examples,
                "note": "Synthetic signals test timing, stems and references; classifier detections on them are false-positive diagnostics, not sound-recognition accuracy."}
    path = OUT / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"manifest": str(path), "sources": len(sources), "mixtures": len(examples),
            "manifest_sha256": file_hash(path)}


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
