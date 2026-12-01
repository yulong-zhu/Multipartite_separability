"""Analytic all-bipartition PPT visibilities for the paper's Eq. (16).

These are full-separability upper bounds under global white noise. The
returned floats can be used as trial visibilities for the numerical fit.
"""
from math import comb, isfinite, sqrt

from separability.states import STATE_NAMES
from separability.structures import _integer


def ppt_upper_bound(n, state, excitations=None):
    """Evaluate the PPT boundary 1 / (1 + 2**n * max_A(s1(A)*s2(A))).

    GHZ and open-chain Cluster reach s1*s2 = 1/2 on an end-qubit cut.
    For W the two Schmidt probabilities across an r vs n-r cut are
    r/n and (n-r)/n, so a most balanced cut gives the bound.

    For Dicke with m excitations the Schmidt probabilities are
    comb(r, j) * comb(n-r, m-j) / comb(n, m). The largest two for each
    cut size give that cut's product. Permutation symmetry reduces the
    comparison to r = 1, ..., n//2. The default m is n//2, as in the
    target-state constructor. A zero- or n-excitation Dicke state is a
    product state with PPT boundary 1.
    """
    n = _integer(n, 'n')
    if n < 2:
        raise ValueError('The all-bipartition PPT bound requires n >= 2')

    if state in ('GHZ', 'Cluster'):
        return 1 / (1 + 2**(n - 1))

    if state == 'W':
        r = n // 2
        squared_product = r * (n - r) / n**2
    elif state == 'Dicke':
        m = n // 2 if excitations is None else _integer(excitations, 'excitations')
        if not 0 <= m <= n:
            raise ValueError('excitations must be an integer in 0..n')
        if m in (0, n):
            return 1.0

        max_weight_product = 0
        for r in range(1, n // 2 + 1):
            right = n - r
            j_min = max(0, m - right)
            j_max = min(m, r)
            weights = sorted(
                (comb(r, j) * comb(right, m - j) for j in range(j_min, j_max + 1)),
                reverse=True,
            )
            # Compare integer products, retaining equal weights of distinct terms.
            max_weight_product = max(max_weight_product, weights[0] * weights[1])
        squared_product = max_weight_product / comb(n, m)**2
    else:
        raise ValueError(f'Unknown target {state!r}; choose from {STATE_NAMES}')

    white_per_basis_state = 1 / 2**n
    return white_per_basis_state / (white_per_basis_state + sqrt(squared_product))


def resolve_trial_visibility(value, n, state, excitations=None):
    """Resolve the PPT option or a manual scalar to a float before calling JAX."""
    if isinstance(value, str) and value.strip().lower() == 'ppt':
        return ppt_upper_bound(n, state, excitations)
    message = 'P_TEST must be "ppt" or a real visibility in [0, 1], such as 0.15.'
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        visibility = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if not isfinite(visibility) or not 0 <= visibility <= 1:
        raise ValueError(message)
    return visibility
