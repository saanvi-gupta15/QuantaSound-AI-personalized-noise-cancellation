
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from quantasound.processing import process_audio


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "integration_audio_v1"
MANIFEST_PATH = FIXTURE_DIR / "manifest.json"
OUTPUT_PATH = ROOT / "reports" / "anc_parameter_sweep.csv"

# Parameter sweep configurations.
FILTER_LENGTHS = [8, 16, 32]

LMS_STEP_SIZES = [0.001, 0.005, 0.01]

NLMS_STEP_SIZES = [0.1, 0.3, 0.5]

RLS_FORGETTING_FACTORS = [0.99, 0.999, 0.9999]
RLS_DELTAS = [0.1, 1.0, 10.0]


def load_audio(entry: dict) -> tuple[int, np.ndarray]:
    path = FIXTURE_DIR / entry["path"]

    if not path.is_file():
        raise FileNotFoundError(f"Missing audio file: {path}")

    actual_hash = __import__("hashlib").sha256(path.read_bytes()).hexdigest()

    if actual_hash != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path.name}")

    sample_rate, audio = wavfile.read(path)

    if audio.ndim != 1:
        raise ValueError(f"{path.name} must be mono.")

    if sample_rate != entry["sample_rate"]:
        raise ValueError(f"Sample-rate mismatch: {path.name}")

    if len(audio) != entry["sample_count"]:
        raise ValueError(f"Sample-count mismatch: {path.name}")

    return sample_rate, audio.astype(np.float64)


def snr_db(clean: np.ndarray, error: np.ndarray) -> float:
    signal_power = float(np.mean(clean ** 2))
    error_power = float(np.mean(error ** 2))

    if error_power <= 1e-15:
        return float("inf")

    if signal_power <= 1e-15:
        return float("-inf")

    return float(10 * np.log10(signal_power / error_power))


def evaluate_configuration(
    mixture_id: str,
    source_count: int,
    sample_rate: int,
    mixed: np.ndarray,
    clean: np.ndarray,
    reference: np.ndarray,
    algorithm: str,
    settings: dict,
) -> dict:

    input_snr = snr_db(clean, mixed - clean)

    result = process_audio(
        mixed_audio=mixed,
        reference_signals=reference,
        sample_rate=sample_rate,
        filter_config={
            "algorithm": algorithm,
            **settings,
        },
        clean_reference=clean,
    )

    processed = result["processed_audio"]
    output_snr = snr_db(clean, processed - clean)

    return {
        "mixture_id": mixture_id,
        "source_count": source_count,
        "algorithm": algorithm,
        "filter_length": settings["filter_length"],
        "step_size": settings.get("step_size", ""),
        "forgetting_factor": settings.get("forgetting_factor", ""),
        "delta": settings.get("delta", ""),
        "input_snr_db": input_snr,
        "output_snr_db": output_snr,
        "snr_improvement_db": output_snr - input_snr,
        "latency_ms": result["metrics"]["latency_ms"],
        "settings": json.dumps(settings, sort_keys=True),
        "reference_type": "offline_oracle_unwanted_stem_sum",
        "data_type": "synthetic_controlled_fixture",
    }


def main() -> None:
    with MANIFEST_PATH.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    fixtures = []

    for fixture in manifest["mixtures"]:
        mixture_id = fixture["mixture_id"]

        sample_rate, mixed = load_audio(fixture["mixture"])
        clean_rate, clean = load_audio(fixture["desired_stem"])
        reference_rate, reference = load_audio(
            fixture["unwanted_reference"]
        )

        if not (sample_rate == clean_rate == reference_rate):
            raise ValueError(f"Sample-rate mismatch: {mixture_id}")

        if not (len(mixed) == len(clean) == len(reference)):
            raise ValueError(f"Length mismatch: {mixture_id}")

        fixtures.append({
            "mixture_id": mixture_id,
            "source_count": fixture["source_count"],
            "sample_rate": sample_rate,
            "mixed": mixed,
            "clean": clean,
            "reference": reference,
        })

    configurations = []

    for filter_length, step_size in itertools.product(
        FILTER_LENGTHS,
        LMS_STEP_SIZES,
    ):
        configurations.append((
            "LMS",
            {
                "filter_length": filter_length,
                "step_size": step_size,
            },
        ))

    for filter_length, step_size in itertools.product(
        FILTER_LENGTHS,
        NLMS_STEP_SIZES,
    ):
        configurations.append((
            "NLMS",
            {
                "filter_length": filter_length,
                "step_size": step_size,
            },
        ))

    for filter_length, forgetting_factor, delta in itertools.product(
        FILTER_LENGTHS,
        RLS_FORGETTING_FACTORS,
        RLS_DELTAS,
    ):
        configurations.append((
            "RLS",
            {
                "filter_length": filter_length,
                "forgetting_factor": forgetting_factor,
                "delta": delta,
            },
        ))

    total = len(configurations) * len(fixtures)
    rows = []
    progress = 0

    print("=" * 60)
    print("QUANTASOUND ANC PARAMETER SWEEP")
    print("=" * 60)
    print(f"Configurations: {len(configurations)}")
    print(f"Fixtures: {len(fixtures)}")
    print(f"Total evaluations: {total}")

    for algorithm, settings in configurations:
        for fixture in fixtures:
            progress += 1

            row = evaluate_configuration(
                mixture_id=fixture["mixture_id"],
                source_count=fixture["source_count"],
                sample_rate=fixture["sample_rate"],
                mixed=fixture["mixed"],
                clean=fixture["clean"],
                reference=fixture["reference"],
                algorithm=algorithm,
                settings=settings,
            )

            rows.append(row)

            print(
                f"[{progress}/{total}] "
                f"{algorithm} {settings} "
                f"on {fixture['mixture_id']} "
                f"-> improvement "
                f"{row['snr_improvement_db']:.3f} dB"
            )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Build a union of all keys so optional algorithm parameters
    # never cause CSV fieldname errors.
    fieldnames = sorted({
        key
        for row in rows
        for key in row.keys()
    })

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="raise",
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 60)
    print("ANC PARAMETER SWEEP COMPLETE")
    print(f"Evaluations: {len(rows)}")
    print(f"Report: {OUTPUT_PATH.relative_to(ROOT)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
