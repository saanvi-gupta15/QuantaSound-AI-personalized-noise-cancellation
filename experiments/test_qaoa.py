
from src.qubo import build_qubo, solve_classical
from src.qaoa import solve_qaoa


def test_qaoa_finds_a_feasible_solution():
    costs = [0.20, 0.50, 0.80, 0.35]
    Q, offset = build_qubo(costs, penalty=2.0)

    result = solve_qaoa(
        Q, offset, p=1, shots=1024, maxiter=60, seed=42
    )

    best = result["best_feasible"]

    assert best is not None
    assert sum(best["bitstring"]) == 1
    assert result["feasible_probability"] > 0
    assert result["feasible_probability"] <= 1


def test_qaoa_result_is_consistent_with_classical_solution():
    costs = [0.20, 0.50, 0.80, 0.35]
    Q, offset = build_qubo(costs, penalty=2.0)

    classical_best, _ = solve_classical(Q, offset)

    result = solve_qaoa(
        Q, offset, p=1, shots=1024, maxiter=60, seed=42
    )

    assert result["best_feasible"] is not None
    assert result["best_feasible"]["energy"] >= classical_best["energy"] - 1e-9
    assert len(result["samples"]) > 0
