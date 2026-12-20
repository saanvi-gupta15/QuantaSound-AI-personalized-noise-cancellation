
import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from src.ising import qubo_to_ising
from src.qiskit_operator import ising_to_operator
from src.qubo import qubo_energy


def build_qaoa_circuit(h, J, gammas, betas, measure=False):
    n = len(h)
    p = len(gammas)

    if len(betas) != p:
        raise ValueError("Gamma and beta arrays must have equal lengths.")

    circuit = QuantumCircuit(n, n if measure else 0)

    # Initial state: equal superposition of all bitstrings.
    circuit.h(range(n))

    for layer in range(p):
        gamma = gammas[layer]
        beta = betas[layer]

        # Cost Hamiltonian: single-qubit Z terms.
        for i in range(n):
            if h[i] != 0:
                circuit.rz(2 * gamma * h[i], i)

        # Cost Hamiltonian: pairwise ZZ terms.
        for (i, j), coefficient in J.items():
            if coefficient != 0:
                circuit.rzz(2 * gamma * coefficient, i, j)

        # Mixer Hamiltonian: X rotations.
        for i in range(n):
            circuit.rx(2 * beta, i)

    if measure:
        circuit.measure(range(n), range(n))

    return circuit


def solve_qaoa(Q, offset=0.0, p=1, shots=1024,
               maxiter=60, seed=42):

    Q = np.asarray(Q, dtype=float)

    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError("Q must be a square matrix.")

    if p < 1 or shots < 1 or maxiter < 1:
        raise ValueError("p, shots and maxiter must be positive.")

    n = Q.shape[0]

    # Convert QUBO to Ising Hamiltonian.
    constant, h, J = qubo_to_ising(Q, offset)

    hamiltonian = ising_to_operator(constant, h, J)

    def objective(parameters):
        gammas = parameters[:p]
        betas = parameters[p:]

        circuit = build_qaoa_circuit(
            h, J, gammas, betas
        )

        state = Statevector.from_instruction(circuit)

        expectation = state.expectation_value(hamiltonian)

        return float(np.real(expectation))

    # Reproducible initial angles.
    rng = np.random.default_rng(seed)

    initial_parameters = np.concatenate([
        rng.uniform(0, 2 * np.pi, p),
        rng.uniform(0, np.pi, p)
    ])

    # Classical optimization of QAOA angles.
    optimization = minimize(
        objective,
        initial_parameters,
        method="COBYLA",
        options={"maxiter": maxiter}
    )

    optimal_parameters = optimization.x

    gammas = optimal_parameters[:p]
    betas = optimal_parameters[p:]

    # Build the optimized circuit with measurements.
    measured_circuit = build_qaoa_circuit(
        h, J, gammas, betas, measure=True
    )

    simulator = AerSimulator()

    compiled_circuit = transpile(
        measured_circuit,
        simulator,
        seed_transpiler=seed
    )

    result = simulator.run(
        compiled_circuit,
        shots=shots,
        seed_simulator=seed
    ).result()

    counts = result.get_counts()

    # Decode Qiskit bitstrings into x0, x1, ..., xn-1.
    samples = []

    for measured_bits, count in counts.items():
        clean_bits = measured_bits.replace(" ", "")
        bits = tuple(int(bit) for bit in clean_bits[::-1])

        energy = qubo_energy(bits, Q, offset)
        feasible = sum(bits) == 1

        samples.append({
            "bitstring": bits,
            "count": count,
            "energy": energy,
            "feasible": feasible
        })

    feasible_samples = [
        sample for sample in samples if sample["feasible"]
    ]

    best_feasible = (
        min(feasible_samples, key=lambda item: item["energy"])
        if feasible_samples else None
    )

    feasible_shots = sum(
        sample["count"] for sample in feasible_samples
    )

    return {
        "best_feasible": best_feasible,
        "samples": samples,
        "counts": counts,
        "feasible_probability": feasible_shots / shots,
        "optimal_parameters": optimal_parameters,
        "expected_energy": objective(optimal_parameters),
        "optimizer_success": optimization.success,
        "optimizer_message": optimization.message,
        "optimizer_iterations": optimization.nfev,
        "shots": shots,
        "depth": p
    }
