
import sys
import json
import time
import platform
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_benchmark_data
from src.configurations import aggregate_configurations
from src.objective import calculate_objective, DEFAULT_WEIGHTS
from src.benchmark import (
    exhaustive_search,
    random_search,
    simulated_annealing,
)
from src.qubo import build_qubo
from src.qaoa import solve_qaoa


# Experiment settings
PENALTY = 2.0
SHOTS = 1024
MAXITER = 60
QAOA_SEEDS = [42, 123, 2026]

csv_path = ROOT / "experiments" / "synthetic_benchmark.csv"

# 1. Prepare data
df = load_benchmark_data(csv_path)
configurations = aggregate_configurations(df)
scored, normalization_ranges = calculate_objective(configurations)

costs = scored["total_cost"].to_numpy()
Q, offset = build_qubo(costs, penalty=PENALTY)

results = []

# 2. Classical methods, including runtime
classical_methods = [
    ("Exhaustive Search", lambda: exhaustive_search(costs)),
    ("Random Search", lambda: random_search(costs, iterations=500, seed=42)),
    ("Simulated Annealing", lambda: simulated_annealing(
        costs, iterations=500, seed=42
    )),
]

for method_name, method_function in classical_methods:
    start = time.perf_counter()
    result = method_function()
    runtime = time.perf_counter() - start

    index = result["best_index"]

    results.append({
        "method": method_name,
        "best_energy": result["best_energy"],
        "best_configuration": (
            f"{scored.iloc[index]['algorithm']}_"
            f"{scored.iloc[index]['filter_length']}"
        ),
        "evaluations": result["evaluations"],
        "runtime_seconds": runtime,
        "feasible_probability": None,
        "optimizer_success": None,
        "seed": 42,
    })

# 3. Repeated QAOA experiments
for seed in QAOA_SEEDS:
    start = time.perf_counter()

    qaoa = solve_qaoa(
        Q,
        offset=offset,
        p=1,
        shots=SHOTS,
        maxiter=MAXITER,
        seed=seed,
    )

    runtime = time.perf_counter() - start
    best = qaoa["best_feasible"]

    if best is not None:
        index = best["bitstring"].index(1)
        configuration = (
            f"{scored.iloc[index]['algorithm']}_"
            f"{scored.iloc[index]['filter_length']}"
        )
        energy = best["energy"]
    else:
        configuration = None
        energy = None

    results.append({
        "method": "QAOA",
        "best_energy": energy,
        "best_configuration": configuration,
        "evaluations": qaoa["optimizer_iterations"],
        "runtime_seconds": runtime,
        "feasible_probability": qaoa["feasible_probability"],
        "optimizer_success": qaoa["optimizer_success"],
        "seed": seed,
    })

# 4. Save benchmark CSV
benchmark_df = pd.DataFrame(results)

output_path = ROOT / "experiments" / "benchmark_results.csv"
benchmark_df.to_csv(output_path, index=False)

print("\nOPTIMIZATION BENCHMARK RESULTS")
print(benchmark_df.to_string(index=False))

# 5. Save reproducibility metadata
metadata = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "data_source": "synthetic",
    "input_file": csv_path.name,
    "number_of_experiments": len(df),
    "number_of_configurations": len(configurations),
    "objective_weights": DEFAULT_WEIGHTS,
    "normalization_ranges": normalization_ranges,
    "qubo_penalty": PENALTY,
    "qaoa": {
        "depth_p": 1,
        "shots": SHOTS,
        "max_iterations": MAXITER,
        "seeds": QAOA_SEEDS,
        "simulator": "Qiskit AerSimulator",
    },
    "software": {
        "python": platform.python_version(),
        "qiskit": version("qiskit"),
        "qiskit_aer": version("qiskit-aer"),
        "numpy": version("numpy"),
        "scipy": version("scipy"),
        "pandas": version("pandas"),
    },
}

metadata_path = ROOT / "experiments" / "experiment_metadata.json"

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

print("\nSaved benchmark results:", output_path)
print("Saved experiment metadata:", metadata_path)
print("\nSource: SYNTHETIC DATA")
print("BENCHMARK AND METADATA COMPLETED")
