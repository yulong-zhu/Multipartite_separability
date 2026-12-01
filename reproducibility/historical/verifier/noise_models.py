"""Physical noise paths and an independent outward-rounded target constructor.

strength always increases noise: 0 = ideal, 1 = completely noisy endpoint.
Dephasing multiplies a one-qubit off-diagonal element by (1-strength).
This is NOT the phase-flip error probability convention.
"""
from __future__ import annotations
import math
import numpy as np
import certify as iv

NOISES = ('global_white', 'local_depolarizing', 'local_dephasing', 'amplitude_damping')
STATES = ('GHZ', 'W', 'Dicke', 'Cluster', 'GHZ_W')


def target_spec(n, state='GHZ', noise='global_white', strength=0., *,
                excitations=None, alpha=.5, white_floor=0.):
    n = int(n)
    if not 2 <= n <= 10:
        raise ValueError('Supported n is 2..10; grouped cases may require much more memory')
    if state not in STATES or noise not in NOISES:
        raise ValueError('Unknown state or noise model')
    for key, x in [('strength', strength), ('alpha', alpha), ('white_floor', white_floor)]:
        if not np.isfinite(x) or not 0 <= x <= 1:
            raise ValueError(f'{key} must lie in [0,1]')
    m = n//2 if excitations is None else int(excitations)
    if not 0 <= m <= n:
        raise ValueError('Dicke excitations must be between 0 and n')
    return dict(n=n, state=state, noise=noise, strength=float(strength),
                excitations=m, alpha=float(alpha), white_floor=float(white_floor))


def validate_target(spec):
    return target_spec(**spec)


def pure_vector(n, state, excitations=None):
    d = 2**n
    v = np.zeros(d, dtype=np.complex128)
    if state == 'GHZ':
        v[[0, d-1]] = 1
    elif state in ('W', 'Dicke'):
        m = 1 if state == 'W' else (n//2 if excitations is None else excitations)
        v[[i for i in range(d) if i.bit_count() == m]] = 1
    elif state == 'Cluster':
        v[:] = [(-1)**sum(((i >> j) & 1)*((i >> (j+1)) & 1)
                         for j in range(n-1)) for i in range(d)]
    else:
        raise ValueError('A mixture has no single ideal pure vector')
    return v / np.linalg.norm(v)


def ideal_density(spec):
    n, state, m = spec['n'], spec['state'], spec['excitations']
    if state == 'GHZ_W':
        a = spec['alpha']
        g, w = pure_vector(n, 'GHZ'), pure_vector(n, 'W')
        return a*np.outer(g,g.conj()) + (1-a)*np.outer(w,w.conj())
    v = pure_vector(n, state, m)
    return np.outer(v, v.conj())


def _axes(n, q):
    axes = (q, n+q) + tuple(j for j in range(2*n) if j not in (q, n+q))
    return axes, tuple(np.argsort(axes))


def apply_local(rho, n, q, noise, strength):
    axes, undo = _axes(n, q)
    a = np.transpose(rho.reshape((2,)*(2*n)), axes).reshape(2,2,-1)
    b = np.empty_like(a)
    s = strength
    if noise == 'local_depolarizing':
        b[0,0] = (1-s/2)*a[0,0] + s/2*a[1,1]
        b[1,1] = s/2*a[0,0] + (1-s/2)*a[1,1]
        f = 1-s
    elif noise == 'local_dephasing':
        b[0,0], b[1,1] = a[0,0], a[1,1]
        f = 1-s
    elif noise == 'amplitude_damping':
        b[0,0] = a[0,0] + s*a[1,1]
        b[1,1] = (1-s)*a[1,1]
        f = math.sqrt(1-s)
    else:
        raise ValueError(noise)
    b[0,1], b[1,0] = f*a[0,1], f*a[1,0]
    return np.transpose(b.reshape((2,)*(2*n)), undo).reshape(2**n,2**n)


def density(spec):
    s = validate_target(spec)
    n, q, noise = s['n'], s['strength'], s['noise']
    rho = ideal_density(s)
    mixed = np.eye(2**n)/2**n
    if noise == 'global_white':
        rho = (1-q)*rho + q*mixed
    else:
        for j in range(n):
            rho = apply_local(rho, n, j, noise, q)
    return (1-s['white_floor'])*rho + s['white_floor']*mixed


def _isqrt(a):
    if np.any(a[1] < 0):
        raise ArithmeticError('Negative interval square root')
    return np.maximum(0.,iv.down(np.sqrt(np.maximum(a[0],0.)))), iv.up(np.sqrt(np.maximum(a[1],0.)))


def _ilocal_component(component, n, q, noise, strength):
    axes, undo = _axes(n,q)
    a = tuple(np.transpose(x.reshape((2,)*(2*n)), axes).reshape(2,2,-1) for x in component)
    at = lambda i,j: (a[0][i,j], a[1][i,j])
    s, one = iv.point(strength), iv.point(1.)
    remain = iv.sub(one,s)
    if noise == 'local_depolarizing':
        half = iv.mul(s,iv.point(.5)); stay = iv.sub(one,half)
        b00 = iv.add(iv.mul(stay,at(0,0)), iv.mul(half,at(1,1)))
        b11 = iv.add(iv.mul(half,at(0,0)), iv.mul(stay,at(1,1)))
        f = remain
    elif noise == 'local_dephasing':
        b00, b11, f = at(0,0), at(1,1), remain
    elif noise == 'amplitude_damping':
        b00 = iv.add(at(0,0),iv.mul(s,at(1,1)))
        b11 = iv.mul(remain,at(1,1)); f = _isqrt(remain)
    else:
        raise ValueError(noise)
    parts = [b00,iv.mul(f,at(0,1)),iv.mul(f,at(1,0)),b11]
    return tuple(np.transpose(np.stack([p[k] for p in parts]).reshape((2,)*(2*n)),undo)
                 .reshape(2**n,2**n) for k in (0,1))


def interval_density(spec):
    """Reconstruct exact path from binary64 parameters; do not enclose a rounded matrix."""
    s = validate_target(spec); n=s['n']; d=2**n
    if s['state'] == 'GHZ_W':
        a = iv.point(s['alpha'])
        rho = iv.cadd(iv.cscale(iv.target_density(n,'GHZ',1.),a),
                      iv.cscale(iv.target_density(n,'W',1.),iv.sub(iv.point(1.),a)))
    else:
        rho = iv.target_density(n,s['state'],1.,s['excitations'])
    mixed = iv.point(np.eye(d)/d), iv.point(np.zeros((d,d)))
    def mix(r, amount):
        a=iv.point(amount)
        return iv.cadd(iv.cscale(r,iv.sub(iv.point(1.),a)),iv.cscale(mixed,a))
    if s['noise'] == 'global_white':
        rho = mix(rho,s['strength'])
    else:
        for j in range(n):
            rho = tuple(_ilocal_component(c,n,j,s['noise'],s['strength']) for c in rho)
    if s['white_floor']:
        rho=mix(rho,s['white_floor'])
    return rho


def monotone_path(spec):
    # Fixed extra white mixing commutes with unital channels, but not with AD.
    return not (spec['noise']=='amplitude_damping' and spec['white_floor']>0)


def metrics(spec):
    """Floating-point diagnostics; these are not certified critical-point values."""
    rho = density(spec); ideal=ideal_density(spec)
    eig, vec = np.linalg.eigh(ideal)
    root=(vec*np.sqrt(np.maximum(0,eig)))@vec.conj().T
    fidelity=float(np.sum(np.sqrt(np.maximum(0,np.linalg.eigvalsh(root@rho@root))))**2)
    if spec['state']!='GHZ_W':
        fidelity=float(np.trace(ideal@rho).real)
    diff=rho-ideal
    return dict(fidelity_to_ideal=float(np.clip(fidelity,0,1)),
                fidelity_convention='squared Uhlmann fidelity; <psi|rho|psi> for pure ideal',
                purity=float(np.trace(rho@rho).real),
                hs_distance_to_ideal=float(np.linalg.norm(diff,'fro')),
                trace_distance_to_ideal=float(np.sum(np.abs(np.linalg.eigvalsh(diff)))/2),
                metric_status='floating-point at the reported path point, not an exact boundary')
