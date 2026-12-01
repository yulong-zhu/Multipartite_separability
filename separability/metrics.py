"""Reference comparisons in Eqs. (16)-(18), separate from membership proofs.

SVD results here are ordinary floating-point diagnostics, not independently
outward-certified upper bounds. The all-cut PPT reference concerns full
separability; it must not be presented as a biseparability upper bound.
"""
import numpy as np
from .structures import bipartitions, _integer


def ppt_reference(psi):
    """Eq. (16): minimum [1+D*s1*s2]^-1 over all nontrivial cuts."""
    psi = np.asarray(psi, dtype=np.complex128)
    if psi.ndim != 1 or psi.size < 4 or psi.size & (psi.size - 1):
        raise ValueError('psi must be a vector of size 2**n with n >= 2')
    if not np.isfinite(psi).all() or not np.isclose(np.vdot(psi, psi).real, 1,
                                                    rtol=1e-12, atol=1e-12):
        raise ValueError('psi must be finite and normalized')
    n = psi.size.bit_length() - 1
    best = None
    for left, right in bipartitions(n):
        matrix = psi.reshape((2,) * n).transpose(left + right).reshape(2**len(left), -1)
        amplitudes = np.linalg.svd(matrix, compute_uv=False)
        value = float(1 / (1 + psi.size * amplitudes[0] * amplitudes[1]))
        if best is None or value < best['p_ppt']:
            best = dict(p_ppt=value, limiting_cut=[list(left), list(right)],
                        schmidt_amplitudes=[float(amplitudes[0]), float(amplitudes[1])])
    best['interpretation'] = 'Numerical full-separability PPT reference; not a directed-rounding certificate'
    return best


def ghz_exact_threshold(n):
    """Eq. (17): known GHZ full-separability threshold under white noise."""
    n = _integer(n, 'n')
    if n < 2:
        raise ValueError('The stated GHZ threshold requires n >= 2')
    return 1 / (1 + 2**(n - 1))


def coverage_ratio(p_lower, p_ppt):
    """Eq. (18): p_L / p_PPT, generally not a ratio to the exact boundary."""
    if not np.isfinite(p_lower) or not np.isfinite(p_ppt):
        raise ValueError('Both visibilities must be finite')
    if not 0 <= p_lower <= 1 or not 0 < p_ppt <= 1:
        raise ValueError('Require 0 <= p_lower <= 1 and 0 < p_ppt <= 1')
    return float(p_lower / p_ppt)
