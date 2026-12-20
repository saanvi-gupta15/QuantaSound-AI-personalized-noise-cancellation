import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_benchmark_data
from src.configurations import aggregate_configurations
from src.objective import calculate_objective
from src.qubo import build_qubo, solve_classical
from src.qaoa import solve_qaoa


# ==========================================
# 1. LOAD AND PROCESS BENCHMARK DATA
# ==========================================

csv_path = ROOT / "experiments" / "synthetic_benchmark.csv"

df = load_benchmark_data(csv_path)

configurations = aggregate_configurations(df)

scored_configurations, normalization_ranges = (
    calculate_objective(configurations)
)

costs = scored_configurations["total_cost"].to_numpy()

print("\nCANDIDATE CONFIGURATIONS")
print(
    scored_configurations[
        ["algorithm", "filter_length", "total_cost"]
    ].to_string(index=False)
)


# ==========================================
# 2. BUILD QUBO
# ==========================================

penalty = 2.0

Q, offset = build_qubo(costs, penalty)

print("\nQUBO MATRIX")
print(Q)

print("\nQUBO OFFSET")
print(offset)


# ==========================================
# 3. CLASSICAL OPTIMIZATION
# ==========================================

classical_result, _ = solve_classical(Q, offset)

classical_bits = classical_result["bitstring"]
classical_index = classical_bits.index(1)

classical_configuration = scored_configurations.iloc[
    classical_index
]

print("\nCLASSICAL OPTIMUM")
print("Bitstring:", classical_bits)
print(
    "Algorithm:",
    classical_configuration["algorithm"]
)
print(
    "Filter length:",
    classical_configuration["filter_length"]
)
print("Energy:", classical_result["energy"])


# ==========================================
# 4. QUANTUM OPTIMIZATION USING QAOA
# ==========================================

qaoa_result = solve_qaoa(
    Q,
    offset=offset,
    p=1,
    shots=1024,
    maxiter=60,
    seed=42
)

print("\nQAOA RESULTS")
print("Best feasible sample:", qaoa_result["best_feasible"])
print(
    "Feasible probability:",
    qaoa_result["feasible_probability"]
)
print("Expected energy:", qaoa_result["expected_energy"])
print("Optimizer success:", qaoa_result["optimizer_success"])
print("Optimizer evaluations:", qaoa_result["optimizer_iterations"])


# ==========================================
# 5. DECODE QAOA CONFIGURATION
# ==========================================

best_qaoa = qaoa_result["best_feasible"]

if best_qaoa is not None:

    qaoa_bits = best_qaoa["bitstring"]
    qaoa_index = qaoa_bits.index(1)

    qaoa_configuration = scored_configurations.iloc[
        qaoa_index
    ]

    print("\nSELECTED QAOA CONFIGURATION")
    print("Bitstring:", qaoa_bits)
    print("Algorithm:", qaoa_configuration["algorithm"])
    print("Filter length:", qaoa_configuration["filter_length"])
    print("Energy:", best_qaoa["energy"])

else:
    print("\nQAOA DID NOT FIND A FEASIBLE CONFIGURATION")


# ==========================================
# 6. FINAL COMPARISON
# ==========================================

print("\nCLASSICAL VS QAOA")

print("Classical energy:", classical_result["energy"])

if best_qaoa is not None:
    print("QAOA energy:", best_qaoa["energy"])
    print(
        "Energy difference:",
        best_qaoa["energy"] - classical_result["energy"]
    )

print("\nEND-TO-END PIPELINE COMPLETED")
print("Source: SYNTHETIC DATA")