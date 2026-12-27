
from qiskit.quantum_info import SparsePauliOp


def ising_to_operator(constant, h, J):
    """
    Convert Ising coefficients into a Qiskit SparsePauliOp.

    Hamiltonian:
        H = constant
            + sum(h[i] * Z_i)
            + sum(J[i,j] * Z_i * Z_j)
    """

    n = len(h)

    if n == 0:
        raise ValueError("At least one qubit is required.")

    if not all(map(lambda x: __import__("math").isfinite(float(x)),
                   [constant, *h, *J.values()])):
        raise ValueError("Hamiltonian coefficients must be finite.")

    terms = []

    # Constant contribution: identity operator
    if constant != 0:
        terms.append(("I" * n, float(constant)))

    # Single-qubit Z terms
    for i in range(n):
        if h[i] != 0:
            label = ["I"] * n
            label[n - 1 - i] = "Z"

            terms.append(("".join(label), float(h[i])))

    # Pairwise ZZ interaction terms
    for (i, j), coefficient in J.items():
        if not (0 <= i < j < n):
            raise ValueError("Invalid qubit pair.")

        if coefficient != 0:
            label = ["I"] * n
            label[n - 1 - i] = "Z"
            label[n - 1 - j] = "Z"

            terms.append(("".join(label), float(coefficient)))

    return SparsePauliOp.from_list(terms).simplify()
