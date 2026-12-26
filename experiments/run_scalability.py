
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.qubo import build_qubo, solve_classical
from src.qaoa import solve_qaoa


# Experiment settings
CONFIGURATION_COUNTS = [4, 6, 8, 10]
PENALTY = 2.0
P = 1
SHOTS = 1024
SEED = 42
MAXITER = 60

OUTPUT_FILE = ROOT / "experiments" / "scalability_results.csv"


def main():

    # Reproducible synthetic costs, shared across experiment sizes.
    rng = np.random.default_rng(2027)
    all_costs = rng.uniform(0.1, 1.0, size=max(CONFIGURATION_COUNTS))

    results = []

    for n in CONFIGURATION_COUNTS:

        print(f"\nTesting {n} configurations ({n} qubits)")

        costs = all_costs[:n]

        Q, offset = build_qubo(costs, penalty=PENALTY)

        # Exact classical search
        start = time.perf_counter()
        classical_result, _ = solve_classical(Q, offset)
        classical_runtime = time.perf_counter() - start

        classical_bits = classical_result["bitstring"]
        classical_index = classical_bits.index(1)
        classical_cost = float(classical_result["energy"])

        # QAOA
        start = time.perf_counter()

        qaoa_result = solve_qaoa(
            Q,
            offset=offset,
            p=P,
            shots=SHOTS,
            maxiter=MAXITER,
            seed=SEED,
        )

        qaoa_runtime = time.perf_counter() - start

        best = qaoa_result["best_feasible"]

        if best is not None:
            qaoa_bits = best["bitstring"]
            qaoa_index = qaoa_bits.index(1)
            qaoa_cost = float(best["energy"])
            matches_classical = qaoa_index == classical_index
        else:
            qaoa_cost = None
            matches_classical = False

        results.append({
            "configuration_count": n,
            "qubit_count": n,
            "classical_optimum_cost": classical_cost,
            "qaoa_best_feasible_cost": qaoa_cost,
            "feasible_probability": float(
                qaoa_result["feasible_probability"]
            ),
            "matches_classical": matches_classical,
            "classical_runtime_seconds": classical_runtime,
            "qaoa_runtime_seconds": qaoa_runtime,
            "optimizer_success": bool(
                qaoa_result["optimizer_success"]
            ),
            "optimizer_iterations": int(
                qaoa_result["optimizer_iterations"]
            ),
        })

        print("Classical cost:", classical_cost)
        print("QAOA cost:", qaoa_cost)
        print("Feasible probability:",
              qaoa_result["feasible_probability"])
        print("Matches classical:", matches_classical)
        print("Classical runtime:", round(classical_runtime, 4))
        print("QAOA runtime:", round(qaoa_runtime, 4))

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_FILE, index=False)

    print("\nSCALABILITY EXPERIMENT COMPLETE")
    print("Saved:", OUTPUT_FILE)
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
