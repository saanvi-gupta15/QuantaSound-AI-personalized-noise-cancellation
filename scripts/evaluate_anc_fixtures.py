
"""Evaluate ANC algorithms on controlled integration fixtures."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import wavfile

from quantasound.processing import process_audio


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "integration_audio_v1"
MANIFEST_PATH = FIXTURE_DIR / "manifest.json"
OUTPUT_PATH = ROOT / "reports" / "anc_fixture_evaluation.csv"

# Tuned configurations selected from the parameter sweep.
ALGORITHMS = {
    "LMS": {
        "algorithm": "LMS",
        "filter_length": 32,
        "step_size": 0.01,
    },
    "NLMS": {
        "algorithm": "NLMS",
        "filter_length": 8,
        "step_size": 0.1,
    },
    "RLS": {
        "algorithm": "RLS",
        "filter_length": 8,
        "forgetting_factor": 0.9999,
        "delta": 1.0,
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_audio(entry: dict) -> tuple[int, np.ndarray]:
    path = FIXTURE_DIR / entry["path"]

    if not path.is_file():
        raise FileNotFoundError(f"Missing fixture audio: {path}")

    if sha256(path) != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")

    sample_rate, audio = wavfile.read(path)

    if audio.ndim != 1:
        raise ValueError(f"{path.name} must be mono audio.")

    if sample_rate != entry["sample_rate"]:
        raise ValueError(f"Sample-rate mismatch for {path.name}")

    if len(audio) != entry["sample_count"]:
        raise ValueError(f"Sample-count mismatch for {path.name}")

    return sample_rate, audio.astype(np.float64)


def snr_db(clean: np.ndarray, error: np.ndarray) -> float:
    signal_power = float(np.mean(clean ** 2))
    error_power = float(np.mean(error ** 2))

    if error_power <= 1e-15:
        return float("inf")

    if signal_power <= 1e-15:
        return float("-inf")

    return float(10 * np.log10(signal_power / error_power))


def make_row(
    mixture_id: str,
    source_count: int,
    algorithm: str,
    sample_rate: int,
    mixed: np.ndarray,
    clean: np.ndarray,
    processed: np.ndarray,
    latency_ms: float,
    settings: str,
) -> dict:
    input_error = mixed - clean
    output_error = processed - clean

    clean_rms = float(np.sqrt(np.mean(clean ** 2)))
    error_rms = float(np.sqrt(np.mean(output_error ** 2)))

    input_snr = snr_db(clean, input_error)
    output_snr = snr_db(clean, output_error)

    return {
        "mixture_id": mixture_id,
        "source_count": source_count,
        "algorithm": algorithm,
        "sample_rate": sample_rate,
        "sample_count": len(mixed),
        "filter_length": (
            0 if algorithm == "BYPASS"
            else json.loads(settings)["filter_length"]
        ),
        "input_snr_db": input_snr,
        "output_snr_db": output_snr,
        "snr_improvement_db": output_snr - input_snr,
        "residual_noise_energy": float(np.mean(output_error ** 2)),
        "reconstruction_error_percent": (
            (error_rms / clean_rms) * 100
            if clean_rms > 1e-15 else None
        ),
        "latency_ms": latency_ms,
        "settings": settings,
        "reference_type": "offline_oracle_unwanted_stem_sum",
        "data_type": "synthetic_controlled_fixture",
    }


def main() -> None:
    with MANIFEST_PATH.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    rows = []

    for fixture in manifest["mixtures"]:
        mixture_id = fixture["mixture_id"]
        source_count = fixture["source_count"]

        sample_rate, mixed = load_audio(fixture["mixture"])
        clean_rate, clean = load_audio(fixture["desired_stem"])
        reference_rate, reference = load_audio(
            fixture["unwanted_reference"]
        )

        if not (sample_rate == clean_rate == reference_rate):
            raise ValueError(f"Sample-rate mismatch in {mixture_id}")

        if not (len(mixed) == len(clean) == len(reference)):
            raise ValueError(f"Audio length mismatch in {mixture_id}")

        print(f"\n{mixture_id} ({source_count} sources)")
        print(f"Sample rate: {sample_rate} Hz | Samples: {len(mixed)}")

        baseline = make_row(
            mixture_id,
            source_count,
            "BYPASS",
            sample_rate,
            mixed,
            clean,
            mixed,
            0.0,
            "no_cancellation",
        )

        rows.append(baseline)
        print(f"  BYPASS: input SNR = {baseline['input_snr_db']:.3f} dB")

        for algorithm_name, settings in ALGORITHMS.items():
            start = perf_counter()

            result = process_audio(
                mixed_audio=mixed,
                reference_signals=reference,
                sample_rate=sample_rate,
                filter_config=settings,
                clean_reference=clean,
            )

            measured_latency = (perf_counter() - start) * 1000

            row = make_row(
                mixture_id,
                source_count,
                algorithm_name,
                sample_rate,
                mixed,
                clean,
                result["processed_audio"],
                measured_latency,
                json.dumps(settings, sort_keys=True),
            )

            rows.append(row)

            print(
                f"  {algorithm_name}: "
                f"output SNR = {row['output_snr_db']:.3f} dB | "
                f"improvement = {row['snr_improvement_db']:.3f} dB | "
                f"latency = {row['latency_ms']:.3f} ms"
            )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys())

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\n========================================")
    print("ANC FIXTURE EVALUATION COMPLETE")
    print(f"Rows written: {len(rows)}")
    print(f"Report: {OUTPUT_PATH.relative_to(ROOT)}")
    print("========================================")


if __name__ == "__main__":
    main()
