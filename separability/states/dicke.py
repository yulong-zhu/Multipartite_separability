"""Symmetric Dicke target |D_N^(m)> in Eq. (15)."""
import math
import operator
import numpy as np
from ._common import qubit_count


def ket(n, excitations=None):
    """Default m=floor(N/2); qubit zero is the leftmost tensor factor."""
    n = qubit_count(n)
    if excitations is None:
        excitations = n // 2
    if isinstance(excitations, bool):
        raise ValueError('excitations must be an integer in 0..n')
    try:
        excitations = operator.index(excitations)
    except TypeError as exc:
        raise ValueError('excitations must be an integer in 0..n') from exc
    if not 0 <= excitations <= n:
        raise ValueError('excitations must be an integer in 0..n')
    vector = np.zeros(2**n, dtype=np.complex128)
    indices = [index for index in range(2**n) if index.bit_count() == excitations]
    vector[indices] = 1 / math.sqrt(math.comb(n, excitations))
    return vector
