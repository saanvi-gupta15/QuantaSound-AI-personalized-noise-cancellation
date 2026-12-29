
from src.qubo import build_qubo, solve_classical, qubo_energy


def test_qubo_selects_lowest_cost_configuration():
    costs = [0.20, 0.50, 0.80, 0.35]
    Q, offset = build_qubo(costs, penalty=2.0)

    best, candidates = solve_classical(Q, offset)

    assert best["bitstring"] == (1, 0, 0, 0)
    assert abs(best["energy"] - 0.20) < 1e-9


def test_qubo_feasible_solutions_select_exactly_one():
    costs = [0.20, 0.50, 0.80, 0.35]
    Q, offset = build_qubo(costs, penalty=2.0)

    best, candidates = solve_classical(Q, offset)

    feasible = [c for c in candidates if c["feasible"]]

    assert len(feasible) == 4
    assert all(sum(c["bitstring"]) == 1 for c in feasible)


def test_qubo_energy():
    costs = [0.20, 0.50, 0.80, 0.35]
    Q, offset = build_qubo(costs, penalty=2.0)

    assert abs(qubo_energy((1, 0, 0, 0), Q, offset) - 0.20) < 1e-9
