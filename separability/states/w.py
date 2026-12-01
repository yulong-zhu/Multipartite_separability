"""W target: the one-excitation Dicke state in Eq. (15)."""
from .dicke import ket as dicke_ket


def ket(n):
    return dicke_ket(n, excitations=1)
