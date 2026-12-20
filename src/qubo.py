
import numpy as np
from itertools import product


def build_qubo(costs, penalty):
    """
    Construct a QUBO matrix for selecting exactly one
    configuration while minimizing its cost.

    Objective:
        E(x) = sum(cost_i * x_i)
               + penalty * (sum(x_i) - 1)^2

    where x_i is binary: 0 or 1.
    """

    costs = np.asarray(costs, dtype=float)

    if costs.ndim != 1 or len(costs) == 0:
        raise ValueError("Costs must be a non-empty 1D array.")

    if not np.all(np.isfinite(costs)):
        raise ValueError("Costs must be finite.")

    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Penalty must be positive and finite.")

    n = len(costs)

    # Construct the QUBO matrix
    Q = np.zeros((n, n), dtype=float)

    # Linear terms, including the one-hot penalty
    for i in range(n):
        Q[i, i] = costs[i] - penalty

    # Quadratic interaction terms
    for i in range(n):
        for j in range(i + 1, n):
            Q[i, j] = 2 * penalty

    # Constant term from the expanded penalty
    offset = penalty

    return Q, offset


def qubo_energy(bitstring, Q, offset=0.0):
    """Calculate the energy of a binary solution."""

    x = np.asarray(bitstring, dtype=float)

    if x.ndim != 1 or len(x) != Q.shape[0]:
        raise ValueError("Bitstring size does not match QUBO.")

    if not np.all(np.isin(x, [0, 1])):
        raise ValueError("Solution must contain only 0 and 1.")

    return float(x @ Q @ x + offset)


def solve_classical(Q, offset=0.0):
    """
    Exhaustively test all binary solutions.
    Suitable for small demonstration problems.
    """

    n = Q.shape[0]

    candidates = []

    for bits in product([0, 1], repeat=n):
        energy = qubo_energy(bits, Q, offset)

        candidates.append({
            "bitstring": bits,
            "energy": energy,
            "feasible": sum(bits) == 1
        })

    feasible_candidates = [
        candidate for candidate in candidates
        if candidate["feasible"]
    ]

    if not feasible_candidates:
        raise ValueError("No feasible solutions found.")

    best = min(feasible_candidates, key=lambda item: item["energy"])

    return best, candidates
