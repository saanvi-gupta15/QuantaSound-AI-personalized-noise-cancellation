
import sys
import time
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_benchmark_data
from src.configurations import aggregate_configurations
from src.objective import calculate_objective
from src.qubo import build_qubo, solve_classical
from src.qaoa import solve_qaoa


# Experiment parameters
DEPTHS = [1, 2, 3]
SHOT_COUNTS = [512, 1024, 2048]
SEEDS = [42, 123, 2026]

PENALTY = 2.0
MAXITER = 60

INPUT_FILE = ROOT / "experiments" / "synthetic_benchmark.csv"
OUTPUT_FILE = ROOT / "experiments" / "qaoa_sensitivity_results.csv"
METADATA_FILE = ROOT / "experiments" / "qaoa_sensitivity_metadata.json"


def main():

    print("Loading benchmark data...")

    df = load_benchmark_data(INPUT_FILE)
    configurations = aggregate_configurations(df)

    scored_configurations, normalization_ranges = (
        calculate_objective(configurations)
    )

    costs = scored_configurations["total_cost"].to_numpy()

    # Construct QUBO and obtain exact classical reference
    Q, offset = build_qubo(costs, penalty=PENALTY)

    classical_result, _ = solve_classical(Q, offset)

    classical_bits = classical_result["bitstring"]
    classical_index = classical_bits.index(1)
    classical_cost = float(classical_result["energy"])

    classical_config = scored_configurations.iloc[classical_index]

    print("\nCLASSICAL REFERENCE")
    print("Configuration:", classical_config["algorithm"],
          classical_config["filter_length"])
    print("Energy:", classical_cost)

    results = []

    total_runs = len(DEPTHS) * len(SHOT_COUNTS) * len(SEEDS)
    run_number = 0

    for p in DEPTHS:
        for shots in SHOT_COUNTS:
            for seed in SEEDS:

                run_number += 1

                print(
                    f"\nRun {run_number}/{total_runs}: "
                    f"p={p}, shots={shots}, seed={seed}"
                )

                start_time = time.perf_counter()

                result = solve_qaoa(
                    Q,
                    offset=offset,
                    p=p,
                    shots=shots,
                    maxiter=MAXITER,
                    seed=seed,
                )

                runtime = time.perf_counter() - start_time

                best = result["best_feasible"]

                if best is not None:
                    bits = best["bitstring"]
                    selected_index = bits.index(1)

                    selected_config = scored_configurations.iloc[
                        selected_index
                    ]

                    best_cost = float(best["energy"])

                    selected_algorithm = selected_config["algorithm"]
                    selected_filter_length = int(
                        selected_config["filter_length"]
                    )

                    matches_classical = (
                        selected_index == classical_index
                    )
                else:
                    best_cost = None
                    selected_algorithm = None
                    selected_filter_length = None
                    matches_classical = False

                results.append({
                    "p": p,
                    "shots": shots,
                    "seed": seed,
                    "best_feasible_cost": best_cost,
                    "feasible_probability": float(
                        result["feasible_probability"]
                    ),
                    "expected_energy": float(
                        result["expected_energy"]
                    ),
                    "optimizer_success": bool(
                        result["optimizer_success"]
                    ),
                    "optimizer_iterations": int(
                        result["optimizer_iterations"]
                    ),
                    "runtime_seconds": runtime,
                    "selected_algorithm": selected_algorithm,
                    "selected_filter_length": selected_filter_length,
                    "matches_classical": matches_classical,
                })

                print("Best feasible cost:", best_cost)
                print(
                    "Feasible probability:",
                    result["feasible_probability"]
                )
                print("Optimizer success:", result["optimizer_success"])
                print("Runtime:", round(runtime, 3), "seconds")

    # Save experiment results
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_FILE, index=False)

    metadata = {
        "input_data": str(INPUT_FILE.name),
        "data_type": "synthetic",
        "number_of_records": len(df),
        "number_of_configurations": len(costs),
        "classical_optimum_energy": classical_cost,
        "classical_optimum_algorithm": str(
            classical_config["algorithm"]
        ),
        "classical_optimum_filter_length": int(
            classical_config["filter_length"]
        ),
        "penalty": PENALTY,
        "depths": DEPTHS,
        "shot_counts": SHOT_COUNTS,
        "seeds": SEEDS,
        "maxiter": MAXITER,
        "total_qaoa_runs": total_runs,
    }

    with open(METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nEXPERIMENT COMPLETE")
    print("Results saved to:", OUTPUT_FILE)
    print("Metadata saved to:", METADATA_FILE)
    print("\nResults preview:")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
