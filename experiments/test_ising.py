
from itertools import product

import numpy as np

from src.qubo import build_qubo, qubo_energy
from src.ising import qubo_to_ising, ising_energy


def test_qubo_and_ising_energies_match():
    costs = [0.20, 0.50, 0.80, 0.35]
    Q, offset = build_qubo(costs, penalty=2.0)

    constant, h, J = qubo_to_ising(Q, offset)

    for bits in product([0, 1], repeat=len(costs)):
        original = qubo_energy(bits, Q, offset)
        converted = ising_energy(bits, constant, h, J)

        assert np.isclose(original, converted)


def test_ising_coefficients_are_finite():
    costs = [0.20, 0.50, 0.80, 0.35]
    Q, offset = build_qubo(costs, penalty=2.0)

    constant, h, J = qubo_to_ising(Q, offset)

    assert np.isfinite(constant)
    assert np.all(np.isfinite(h))
    assert all(np.isfinite(value) for value in J.values())
