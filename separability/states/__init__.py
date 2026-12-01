"""Target-state dispatch; individual definitions are in separate modules.

All basis indices use qubit 0 as the leftmost tensor factor. The current
paper's Cluster means the open-chain graph state, not a legacy state label.
"""
from . import ghz, w, dicke, cluster

STATE_NAMES = ('GHZ', 'W', 'Dicke', 'Cluster')


def pure_state(n, name, excitations=None):
    """Eq. (15): normalized complex128 target ket."""
    if name == 'GHZ':
        return ghz.ket(n)
    if name == 'W':
        return w.ket(n)
    if name == 'Dicke':
        return dicke.ket(n, excitations)
    if name == 'Cluster':
        return cluster.ket(n)
    raise ValueError(f'Unknown target {name!r}; choose from {STATE_NAMES}')


def state_basis(n, name):
    """Eqs. (7)-(8): stabilizer eigenbasis, or None for W/Dicke."""
    if name == 'GHZ':
        return ghz.stabilizer_basis(n)
    if name == 'Cluster':
        return cluster.stabilizer_basis(n)
    if name in ('W', 'Dicke'):
        return None
    raise ValueError(f'Unknown target {name!r}; choose from {STATE_NAMES}')
