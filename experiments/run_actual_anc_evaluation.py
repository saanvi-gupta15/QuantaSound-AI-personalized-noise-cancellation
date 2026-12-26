
import itertools
import json
import sys
import time
from pathlib import Path

# ---------------------------------------------------------
# 1. PROJECT PATHS AND IMPORTS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.qaoa import solve_qaoa


# ---------------------------------------------------------
# 2. EXPERIMENT SETTINGS
# ---------------------------------------------------------

INPUT_FILE = EXPERIMENTS_DIR / "anc_parameter_sweep.csv"

SNR_WEIGHT = 0.65
LATENCY_WEIGHT = 0.35

SCREENED_CANDIDATES = 8
PENALTY = 2.0

EXPECTED_MIXTURES = 3


# ---------------------------------------------------------
# 3. LOAD AND AGGREGATE ANC PARAMETER SWEEP
# ---------------------------------------------------------

def aggregate_configurations():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"ANC parameter sweep file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "algorithm",
        "filter_length",
        "latency_ms",
        "snr_improvement_db",
        "mixture_id",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("ANC parameter sweep is empty.")

    # Group rows belonging to the same ANC configuration.
    parameter_columns = [
        "algorithm",
        "filter_length",
        "step_size",
        "forgetting_factor",
        "delta",
    ]

    parameter_columns = [
        column for column in parameter_columns
        if column in df.columns
    ]

    grouped = (
        df.groupby(
            parameter_columns,
            dropna=False
        )
        .agg(
            mean_snr_improvement=(
                "snr_improvement_db", "mean"
            ),
            mean_latency_ms=(
                "latency_ms", "mean"
            ),
            mixture_count=(
                "mixture_id", "nunique"
            ),
            trial_count=(
                "mixture_id", "size"
            ),
        )
        .reset_index()
    )

    # Ensure every configuration was evaluated on all mixtures.
    incomplete = grouped[
        grouped["mixture_count"] != EXPECTED_MIXTURES
    ]

    if not incomplete.empty:
        raise ValueError(
            "Some configurations were not evaluated "
            "on all expected mixtures."
        )

    print("\nANC DATA SUMMARY")
    print("----------------")
    print(f"Input rows: {len(df)}")
    print(f"Configurations: {len(grouped)}")
    print(f"Mixtures per configuration: {EXPECTED_MIXTURES}")

    return grouped


# ---------------------------------------------------------
# 4. CALCULATE NORMALIZED OBJECTIVE
# ---------------------------------------------------------

def calculate_objective(df):

    result = df.copy()

    if not np.isclose(
        SNR_WEIGHT + LATENCY_WEIGHT, 1.0
    ):
        raise ValueError("Objective weights must sum to 1.")

    snr_min = result["mean_snr_improvement"].min()
    snr_max = result["mean_snr_improvement"].max()

    latency_min = result["mean_latency_ms"].min()
    latency_max = result["mean_latency_ms"].max()

    # Higher SNR improvement is better.
    if snr_max == snr_min:
        result["snr_cost"] = 0.0
    else:
        result["snr_cost"] = (
            snr_max - result["mean_snr_improvement"]
        ) / (snr_max - snr_min)

    # Lower latency is better.
    if latency_max == latency_min:
        result["latency_cost"] = 0.0
    else:
        result["latency_cost"] = (
            result["mean_latency_ms"] - latency_min
        ) / (latency_max - latency_min)

    result["objective_cost"] = (
        SNR_WEIGHT * result["snr_cost"]
        + LATENCY_WEIGHT * result["latency_cost"]
    )

    return (
        result.sort_values("objective_cost")
        .reset_index(drop=True)
    )


# ---------------------------------------------------------
# 5. BUILD ONE-HOT QUBO
# ---------------------------------------------------------

def build_one_hot_qubo(costs, penalty):

    n = len(costs)

    Q = np.zeros((n, n), dtype=float)

    for i in range(n):

        Q[i, i] = costs[i] - penalty

        for j in range(i + 1, n):
            Q[i, j] = 2.0 * penalty

    offset = penalty

    return Q, offset


# ---------------------------------------------------------
# 6. CLASSICAL EXHAUSTIVE SEARCH
# ---------------------------------------------------------

def exhaustive_classical(Q, offset):

    n = Q.shape[0]

    start = time.perf_counter()

    best_energy = float("inf")
    best_bits = None

    for bits in itertools.product([0, 1], repeat=n):

        # Enforce exactly one selected configuration.
        if sum(bits) != 1:
            continue

        x = np.array(bits, dtype=float)

        energy = float(x @ Q @ x + offset)

        if energy < best_energy:
            best_energy = energy
            best_bits = bits

    runtime = time.perf_counter() - start

    return best_bits, best_energy, runtime


# ---------------------------------------------------------
# 7. NORMALIZE QAOA BITSTRING FORMAT
# ---------------------------------------------------------

def parse_bitstring(bitstring):

    if isinstance(bitstring, str):

        cleaned = (
            bitstring
            .replace("(", "")
            .replace(")", "")
            .replace("[", "")
            .replace("]", "")
            .replace(",", "")
            .replace(" ", "")
        )

        return tuple(int(value) for value in cleaned)

    return tuple(int(value) for value in bitstring)


# ---------------------------------------------------------
# 8. MAIN EVALUATION
# ---------------------------------------------------------

def main():

    # Load and aggregate the ANC parameter sweep.
    configurations = aggregate_configurations()

    # Calculate objective for all configurations.
    evaluated = calculate_objective(configurations)

    all_scores_file = (
        EXPERIMENTS_DIR / "anc_configuration_scores.csv"
    )

    evaluated.to_csv(all_scores_file, index=False)

    print("\nTOP ANC CONFIGURATIONS")
    print("----------------------")

    display_columns = [
        "algorithm",
        "filter_length",
        "mean_snr_improvement",
        "mean_latency_ms",
        "objective_cost",
    ]

    print(
        evaluated[display_columns]
        .head(SCREENED_CANDIDATES)
        .to_string(index=False)
    )

    # -----------------------------------------------------
    # Screen the best eight configurations for QAOA.
    # -----------------------------------------------------

    candidates = (
        evaluated.head(SCREENED_CANDIDATES)
        .copy()
        .reset_index(drop=True)
    )

    if len(candidates) < 2:
        raise ValueError(
            "At least two configurations are required."
        )

    costs = candidates["objective_cost"].to_numpy()

    Q, offset = build_one_hot_qubo(
        costs,
        PENALTY
    )

    # -----------------------------------------------------
    # Classical optimum
    # -----------------------------------------------------

    classical_bits, classical_energy, classical_runtime = (
        exhaustive_classical(Q, offset)
    )

    classical_index = classical_bits.index(1)

    print("\nCLASSICAL EXHAUSTIVE SEARCH")
    print("---------------------------")
    print(f"Selected candidate: {classical_index}")
    print(f"Objective cost: {classical_energy:.8f}")
    print(f"Runtime: {classical_runtime:.6f} seconds")

    # -----------------------------------------------------
    # QAOA optimization
    # -----------------------------------------------------

    print("\nRUNNING QAOA...")
    qaoa_start = time.perf_counter()

    qaoa_result = solve_qaoa(
        Q,
        offset=offset,
        p=1,
        shots=1024,
        maxiter=60,
        seed=42,
    )

    qaoa_runtime = time.perf_counter() - qaoa_start

    feasible = qaoa_result.get("best_feasible")

    if feasible is None:
        raise RuntimeError(
            "QAOA did not return a feasible one-hot solution."
        )

    qaoa_bits = parse_bitstring(
        feasible["bitstring"]
    )

    if len(qaoa_bits) != len(candidates):
        raise ValueError(
            "QAOA bitstring length does not match "
            "the number of candidate configurations."
        )

    if sum(qaoa_bits) != 1:
        raise ValueError(
            "QAOA returned a solution that violates "
            "the one-hot constraint."
        )

    qaoa_index = qaoa_bits.index(1)

    qaoa_energy = float(feasible["energy"])

    print("\nQAOA RESULTS")
    print("------------")
    print(f"Selected candidate: {qaoa_index}")
    print(f"Bitstring: {qaoa_bits}")
    print(f"Objective cost: {qaoa_energy:.8f}")
    print(
        "Feasible probability:",
        qaoa_result["feasible_probability"]
    )
    print(f"Runtime: {qaoa_runtime:.6f} seconds")
    print(
        "Optimizer success:",
        qaoa_result["optimizer_success"]
    )
    print(
        "Optimizer iterations:",
        qaoa_result["optimizer_iterations"]
    )

    # -----------------------------------------------------
    # 9. DISPLAY SELECTED ANC CONFIGURATIONS
    # -----------------------------------------------------

    classical_configuration = (
        candidates.iloc[classical_index]
    )

    qaoa_configuration = (
        candidates.iloc[qaoa_index]
    )

    print("\nSELECTED ANC CONFIGURATIONS")
    print("--------------------------")

    print("\nClassical selection:")
    print(
        classical_configuration[display_columns]
        .to_string()
    )

    print("\nQAOA selection:")
    print(
        qaoa_configuration[display_columns]
        .to_string()
    )

    # -----------------------------------------------------
    # 10. SAVE COMPARISON RESULTS
    # -----------------------------------------------------

    comparison = candidates.copy()

    comparison["classical_selected"] = False
    comparison["qaoa_selected"] = False

    comparison.loc[
        classical_index, "classical_selected"
    ] = True

    comparison.loc[
        qaoa_index, "qaoa_selected"
    ] = True

    comparison_file = (
        EXPERIMENTS_DIR / "anc_qaoa_evaluation.csv"
    )

    comparison.to_csv(
        comparison_file,
        index=False
    )

    # -----------------------------------------------------
    # 11. SAVE EXPERIMENT SUMMARY
    # -----------------------------------------------------

    summary = {
        "input_file": INPUT_FILE.name,
        "total_configurations": int(len(evaluated)),
        "screened_candidates": int(len(candidates)),
        "mixtures_per_configuration": EXPECTED_MIXTURES,
        "objective_weights": {
            "snr_improvement": SNR_WEIGHT,
            "latency": LATENCY_WEIGHT,
        },
        "classical": {
            "selected_candidate": int(classical_index),
            "objective_cost": float(classical_energy),
            "runtime_seconds": float(classical_runtime),
        },
        "qaoa": {
            "selected_candidate": int(qaoa_index),
            "bitstring": list(qaoa_bits),
            "objective_cost": float(qaoa_energy),
            "feasible_probability": float(
                qaoa_result["feasible_probability"]
            ),
            "runtime_seconds": float(qaoa_runtime),
            "optimizer_success": bool(
                qaoa_result["optimizer_success"]
            ),
            "optimizer_iterations": int(
                qaoa_result["optimizer_iterations"]
            ),
        },
        "same_configuration_selected": (
            classical_index == qaoa_index
        ),
        "quantum_advantage_claimed": False,
    }

    summary_file = (
        EXPERIMENTS_DIR / "anc_qaoa_evaluation_summary.json"
    )

    with open(summary_file, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    # -----------------------------------------------------
    # 12. FINAL SUMMARY
    # -----------------------------------------------------

    print("\nFINAL COMPARISON")
    print("----------------")
    print(
        "Same configuration selected:",
        classical_index == qaoa_index
    )
    print(
        f"Classical runtime: {classical_runtime:.6f} seconds"
    )
    print(
        f"QAOA runtime: {qaoa_runtime:.6f} seconds"
    )

    print("\nSaved files:")
    print(all_scores_file)
    print(comparison_file)
    print(summary_file)


if __name__ == "__main__":
    main()