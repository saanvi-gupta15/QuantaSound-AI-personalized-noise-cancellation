
import numpy as np


def validate_costs(costs):
    costs = np.asarray(costs, dtype=float)

    if costs.ndim != 1 or len(costs) == 0:
        raise ValueError("Costs must be a non-empty 1D array.")

    if not np.all(np.isfinite(costs)):
        raise ValueError("Costs must be finite.")

    return costs


def exhaustive_search(costs):
    costs = validate_costs(costs)

    best_index = int(np.argmin(costs))

    return {
        "method": "Exhaustive Search",
        "best_index": best_index,
        "best_energy": float(costs[best_index]),
        "evaluations": len(costs)
    }


def random_search(costs, iterations=500, seed=42):
    costs = validate_costs(costs)

    if iterations <= 0:
        raise ValueError("Iterations must be positive.")

    rng = np.random.default_rng(seed)
    sampled_indices = rng.integers(0, len(costs), size=iterations)

    sampled_costs = costs[sampled_indices]
    best_position = int(np.argmin(sampled_costs))
    best_index = int(sampled_indices[best_position])

    return {
        "method": "Random Search",
        "best_index": best_index,
        "best_energy": float(costs[best_index]),
        "evaluations": iterations
    }


def simulated_annealing(
    costs,
    iterations=500,
    initial_temp=1.0,
    cooling_rate=0.99,
    seed=42
):
    costs = validate_costs(costs)

    if iterations <= 0:
        raise ValueError("Iterations must be positive.")

    if initial_temp <= 0:
        raise ValueError("Initial temperature must be positive.")

    if not 0 < cooling_rate < 1:
        raise ValueError("Cooling rate must be between 0 and 1.")

    rng = np.random.default_rng(seed)

    current = int(rng.integers(0, len(costs)))
    best = current
    temperature = initial_temp

    evaluations = 1

    for _ in range(iterations - 1):
        if len(costs) == 1:
            break

        candidate = int(rng.integers(0, len(costs) - 1))

        # Ensure the candidate differs from the current solution.
        if candidate >= current:
            candidate += 1

        candidate_energy = costs[candidate]
        current_energy = costs[current]

        difference = candidate_energy - current_energy

        if difference < 0:
            current = candidate
        elif rng.random() < np.exp(-difference / temperature):
            current = candidate

        if costs[current] < costs[best]:
            best = current

        temperature *= cooling_rate
        evaluations += 1

    return {
        "method": "Simulated Annealing",
        "best_index": int(best),
        "best_energy": float(costs[best]),
        "evaluations": evaluations
    }
