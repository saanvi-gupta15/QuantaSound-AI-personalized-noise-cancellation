
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

# Allow imports from the src directory
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantasound.anc import lms, nlms, rls


SAMPLE_RATE = 16000
DURATION = 2
TRIALS = 5
FILTER_LENGTH = 8

OUTPUT_DIR = ROOT / "reports"
OUTPUT_FILE = OUTPUT_DIR / "anc_benchmark_results.csv"


def calculate_snr(clean: np.ndarray, signal: np.ndarray) -> float:
    noise = clean - signal
    signal_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2) + 1e-12

    return float(10 * np.log10(signal_power / noise_power))


def create_signals(seed: int):
    rng = np.random.default_rng(seed)

    samples = SAMPLE_RATE * DURATION
    time_axis = np.arange(samples) / SAMPLE_RATE

    clean = (
        0.6 * np.sin(2 * np.pi * 440 * time_axis)
        + 0.3 * np.sin(2 * np.pi * 880 * time_axis)
    )

    reference = rng.normal(0, 0.2, samples)

    noise = np.convolve(
        reference,
        np.array([0.7, 0.3]),
        mode="full"
    )[:samples]

    mixed = clean + noise

    return clean, reference, mixed


def run_algorithm(algorithm, mixed, reference):
    if algorithm == "LMS":
        return lms(
            mixed,
            reference,
            filter_length=FILTER_LENGTH,
            step_size=0.01,
        )

    if algorithm == "NLMS":
        return nlms(
            mixed,
            reference,
            filter_length=FILTER_LENGTH,
            step_size=0.05,
        )

    if algorithm == "RLS":
        return rls(
            mixed,
            reference,
            filter_length=FILTER_LENGTH,
            forgetting_factor=0.99,
            delta=1.0,
        )

    raise ValueError(f"Unknown algorithm: {algorithm}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    algorithms = ["LMS", "NLMS", "RLS"]
    rows = []

    print("\nQUANTASOUND ANC REPEATED BENCHMARK")
    print("=" * 75)
    print(f"Trials per algorithm: {TRIALS}")
    print(f"Sample rate: {SAMPLE_RATE} Hz")
    print(f"Filter length: {FILTER_LENGTH}")
    print()

    for algorithm in algorithms:
        trial_results = []

        for trial in range(TRIALS):
            clean, reference, mixed = create_signals(seed=100 + trial)

            start = time.perf_counter()

            result = run_algorithm(
                algorithm,
                mixed,
                reference,
            )

            latency_ms = (
                time.perf_counter() - start
            ) * 1000

            processed = np.asarray(result["output"])

            input_snr = calculate_snr(clean, mixed)
            output_snr = calculate_snr(clean, processed)

            residual_noise_energy = float(
                np.mean((clean - processed) ** 2)
            )

            distortion = float(
                np.sqrt(residual_noise_energy)
                / (np.sqrt(np.mean(clean ** 2)) + 1e-12)
                * 100
            )

            trial_results.append({
                "input_snr_db": input_snr,
                "output_snr_db": output_snr,
                "residual_noise_energy": residual_noise_energy,
                "distortion": distortion,
                "latency_ms": latency_ms,
            })

        averages = {
            key: float(np.mean([r[key] for r in trial_results]))
            for key in trial_results[0]
        }

        rows.append({
            "experiment_id": f"ANC_{algorithm}_REPEATED",
            "audio_id": "synthetic_001",
            "noise_classes": "correlated_synthetic_noise",
            "context": "controlled_simulation",
            "preference_profile_id": "default",
            "algorithm": algorithm,
            "filter_length": FILTER_LENGTH,
            "step_size": 0.01 if algorithm == "LMS"
                         else 0.05 if algorithm == "NLMS"
                         else "",
            "forgetting_factor": 0.99 if algorithm == "RLS" else "",
            "input_snr_db": averages["input_snr_db"],
            "output_snr_db": averages["output_snr_db"],
            "residual_noise_energy": averages["residual_noise_energy"],
            "distortion": averages["distortion"],
            "latency_ms": averages["latency_ms"],
            "preference_error": "",
        })

        print(f"Algorithm: {algorithm}")
        print(f"Average input SNR: {averages['input_snr_db']:.3f} dB")
        print(f"Average output SNR: {averages['output_snr_db']:.3f} dB")
        print(
            "Average residual noise energy: "
            f"{averages['residual_noise_energy']:.8f}"
        )
        print(f"Average distortion: {averages['distortion']:.3f}%")
        print(f"Average latency: {averages['latency_ms']:.3f} ms")
        print("-" * 75)

    fieldnames = [
        "experiment_id",
        "audio_id",
        "noise_classes",
        "context",
        "preference_profile_id",
        "algorithm",
        "filter_length",
        "step_size",
        "forgetting_factor",
        "input_snr_db",
        "output_snr_db",
        "residual_noise_energy",
        "distortion",
        "latency_ms",
        "preference_error",
    ]

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nBenchmark completed.")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
