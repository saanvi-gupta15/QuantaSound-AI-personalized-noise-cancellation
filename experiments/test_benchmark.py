from src.benchmark import (
    exhaustive_search,
    random_search,
    simulated_annealing
)


def test_exhaustive_search_finds_lowest_cost():
    costs = [0.20, 0.50, 0.80, 0.35]

    result = exhaustive_search(costs)

    assert result["best_index"] == 0
    assert result["best_energy"] == 0.20
    assert result["evaluations"] == len(costs)


def test_random_search_returns_valid_result():
    costs = [0.20, 0.50, 0.80, 0.35]

    result = random_search(
        costs,
        iterations=500,
        seed=42
    )

    assert result["best_index"] in range(len(costs))
    assert result["best_energy"] >= min(costs)
    assert result["evaluations"] == 500


def test_simulated_annealing_returns_valid_result():
    costs = [0.20, 0.50, 0.80, 0.35]

    result = simulated_annealing(
        costs,
        iterations=500,
        initial_temp=1.0,
        cooling_rate=0.99,
        seed=42
    )

    assert result["best_index"] in range(len(costs))
    assert result["best_energy"] >= min(costs)
    assert result["evaluations"] > 0