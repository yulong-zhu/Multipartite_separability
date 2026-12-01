"""GHZ target and its stabilizer eigenbasis: Eqs. (15), (7)-(8)."""
import numpy as np
from ._common import qubit_count


def ket(n):
    n = qubit_count(n)
    vector = np.zeros(2**n, dtype=np.complex128)
    vector[[0, -1]] = 1 / np.sqrt(2)
    return vector


def stabilizer_basis(n):
    """Columns are GHZ +/- pairs; column zero is the target ket."""
    n = qubit_count(n)
    dimension = 2**n
    basis = np.zeros((dimension, dimension), dtype=np.float64)
    for index in range(dimension // 2):
        complement = dimension - 1 - index
        basis[index, index] = basis[complement, index] = 1 / np.sqrt(2)
        basis[index, index + dimension // 2] = 1 / np.sqrt(2)
        basis[complement, index + dimension // 2] = -1 / np.sqrt(2)
    return basis
