
import numpy as np


def qubo_to_ising(Q, offset=0.0):
    """
    Convert an upper-triangular QUBO matrix into Ising form.

    QUBO convention:
        E(x) = x.T @ Q @ x + offset

    Ising convention:
        H = constant + sum(h_i * Z_i)
                    + sum(J_ij * Z_i * Z_j)
    """

    Q = np.asarray(Q, dtype=float)

    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError("Q must be a square matrix.")

    if not np.all(np.isfinite(Q)) or not np.isfinite(offset):
        raise ValueError("Q and offset must be finite.")

    if not np.allclose(Q, np.triu(Q)):
        raise ValueError("Q must be upper triangular.")

    n = Q.shape[0]

    # Constant contribution
    constant = float(offset)

    # Single-qubit Z coefficients
    h = np.zeros(n, dtype=float)

    # Pairwise Z_i Z_j coefficients
    J = {}

    # Convert diagonal terms
    for i in range(n):
        q = Q[i, i]

        constant += q / 2
        h[i] -= q / 2

    # Convert quadratic interactions
    for i in range(n):
        for j in range(i + 1, n):
            q = Q[i, j]

            constant += q / 4
            h[i] -= q / 4
            h[j] -= q / 4

            if q != 0:
                J[(i, j)] = q / 4

    return constant, h, J


def ising_energy(bitstring, constant, h, J):
    """Evaluate the Ising energy of a binary solution."""

    x = np.asarray(bitstring, dtype=int)

    if x.ndim != 1 or len(x) != len(h):
        raise ValueError("Bitstring size does not match coefficients.")

    if not np.all(np.isin(x, [0, 1])):
        raise ValueError("Bitstring must contain only 0 and 1.")

    # Binary 0 maps to Z eigenvalue +1.
    # Binary 1 maps to Z eigenvalue -1.
    z = 1 - 2 * x

    energy = constant + np.dot(h, z)

    for (i, j), coefficient in J.items():
        energy += coefficient * z[i] * z[j]

    return float(energy)
