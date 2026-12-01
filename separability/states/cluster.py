"""Open-chain cluster target: product_j CZ_(j,j+1)|+>^N, Eq. (15)."""
import numpy as np
from ._common import qubit_count


def ket(n):
    n = qubit_count(n)
    # Each neighbouring 11 pair contributes the phase -1 from CZ.
    signs = [(-1)**((index & (index >> 1)).bit_count()) for index in range(2**n)]
    return np.asarray(signs, dtype=np.complex128) / np.sqrt(2**n)


def stabilizer_basis(n):
    """Graph basis Z^a|C_N>; columns indexed by a and column zero is target."""
    n = qubit_count(n)
    dimension = 2**n
    phases = np.asarray([[(-1)**((row & column).bit_count())
                          for column in range(dimension)]
                         for row in range(dimension)], dtype=np.float64)
    return ket(n).real[:, None] * phases
