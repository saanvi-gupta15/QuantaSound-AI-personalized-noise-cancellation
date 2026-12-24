
from itertools import product

import numpy as np
from qiskit.quantum_info import Statevector

from src.qubo import build_qubo, qubo_energy
from src.ising import qubo_to_ising
from src.qiskit_operator import ising_to_operator


def test_qiskit_hamiltonian_matches_qubo_energies():
    costs = [0.20, 0.50, 0.80, 0.35]
    Q, offset = build_qubo(costs, penalty=2.0)

    constant, h, J = qubo_to_ising(Q, offset)
    hamiltonian = ising_to_operator(constant, h, J)

    for bits in product([0, 1], repeat=len(costs)):
        index = sum(bit << i for i, bit in enumerate(bits))

        state = Statevector.from_int(
            index, dims=2 ** len(costs)
        )

        qiskit_energy = np.real(
            state.expectation_value(hamiltonian)
        )

        original_energy = qubo_energy(bits, Q, offset)

        assert np.isclose(qiskit_energy, original_energy)


def test_hamiltonian_is_hermitian():
    costs = [0.20, 0.50, 0.80, 0.35]
    Q, offset = build_qubo(costs, penalty=2.0)

    constant, h, J = qubo_to_ising(Q, offset)
    hamiltonian = ising_to_operator(constant, h, J)

    matrix = hamiltonian.to_matrix()
    assert np.allclose(matrix, matrix.conj().T)
