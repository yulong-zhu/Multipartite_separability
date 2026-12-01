"""Independent saved-record verification: Eq. (14), Appendix B.

Input binary64 coordinates and weights define exact rational block projectors.
No JAX loss, trained matrix, eigensolver or reference decomposition is trusted.
Only the paper's generic Pauli-ball correction is used.
"""
from __future__ import annotations
import hashlib
import io
import json
import math
import time
from pathlib import Path
from decimal import Decimal, ROUND_FLOOR
import numpy as np
from . import intervals as iv
from .structures import validate_spec, permutation_invariant

csub = iv.csub
czero = iv.czero


def _integer(value, label):
    a = np.asarray(value)
    if a.shape != () or a.dtype.kind not in 'iu':
        raise ValueError(f'{label} must be a scalar integer')
    return int(a)


def _real_array(value, label):
    a = np.asarray(value)
    # Appendix B defines the stored binary64 values themselves as exact input.
    # Converting arbitrary integers (e.g. uint64 > 2**53) would change them.
    if a.dtype.kind != 'f' or a.dtype.itemsize != 8 or not np.all(np.isfinite(a)):
        raise ValueError(f'{label} must contain finite binary64 real numbers')
    return a.astype(np.float64)


def load_record(path):
    """Validate the entire record before trusting its exact-state definition (B1)."""
    path = Path(path)
    payload = path.read_bytes()
    with np.load(io.BytesIO(payload), allow_pickle=False) as f:
        a = {key: np.asarray(f[key]) for key in f.files}
    required = {'format_version', 'n', 'name', 'excitations', 'p', 'spec_json',
                'terms_per_partition', 'weights_rational', 'symmetry'}
    if not required.issubset(a):
        raise ValueError(f'Missing record fields: {sorted(required.difference(a))}')
    if str(a['format_version']) != 'paper_v1':
        raise ValueError('Expected a paper_v1 checkpoint; historical formats need explicit conversion')
    n = _integer(a['n'], 'n')
    if not 2 <= n <= 10:
        raise ValueError('This release validates records for 2..10 qubits')
    name = str(a['name'])
    if name not in ('GHZ', 'W', 'Dicke', 'Cluster'):
        raise ValueError('Unknown target state')
    p_value = _real_array(a['p'], 'p')
    if p_value.shape != () or not 0 <= p_value <= 1:
        raise ValueError('Visibility must be a scalar in [0,1]')
    p = float(p_value)
    saved_spec = json.loads(str(a['spec_json']))
    spec = validate_spec(saved_spec)
    # In a saved record, factor_{pi}_{bi} and each tensor coordinate are tied
    # to the literal partition/block/qubit order. Normalizing this order here
    # would reinterpret the stored state, even when all factor shapes match.
    # The writer canonicalizes before creating factors; the verifier must
    # reject a noncanonical record instead of silently relabelling its state.
    if saved_spec['partitions'] != spec['partitions']:
        raise ValueError('Saved partition, block and qubit order must be canonical; '
                         'reordering a record without its factors changes its state')
    if spec['n'] != n:
        raise ValueError('Target and structure n differ')
    m = _integer(a['excitations'], 'excitations')
    if name == 'W' and m != 1:
        raise ValueError('W requires one excitation')
    if name == 'Dicke' and not 0 <= m <= n:
        raise ValueError('Dicke excitation number outside 0..n')
    symmetry = str(a['symmetry'])
    if symmetry not in ('none', 'stabilizer', 'orbit'):
        raise ValueError('Unknown symmetry average')
    if symmetry == 'stabilizer' and name not in ('GHZ', 'Cluster'):
        raise ValueError('Stabilizer average requires GHZ or open-chain Cluster')
    if symmetry == 'orbit' and (name not in ('W', 'Dicke') or not permutation_invariant(spec)):
        raise ValueError('Orbit average requires a Dicke target and permutation-invariant partition family')
    r = _integer(a['terms_per_partition'], 'terms_per_partition')
    if r < 1:
        raise ValueError('At least one seed per partition is required')
    weights = _real_array(a['weights_rational'], 'weights')
    if weights.shape != (len(spec['partitions'])*r,):
        raise ValueError('Weight count does not match saved partition allocation')
    _weights(weights)
    factors = []
    for pi, partition in enumerate(spec['partitions']):
        row = []
        for bi, block in enumerate(partition):
            key = f'factor_{pi}_{bi}'
            if key not in a:
                raise ValueError(f'Missing block coordinates: {key}')
            raw = _real_array(a[key], 'block coordinates')
            if raw.shape != (r, 2**len(block), 2):
                raise ValueError('Block coordinate shape disagrees with the saved partition')
            norm = iv.isum(iv.add(iv.square(iv.point(raw[..., 0])),
                                 iv.square(iv.point(raw[..., 1]))), axis=1)
            iv.finite(norm)
            if np.any(norm[0] <= 0):
                raise ArithmeticError('Zero or uncertifiable normalization denominator')
            row.append(raw)
        factors.append(row)
    fsep = len(factors) == 1 and all(len(b) == 1 for b in spec['partitions'][0])
    if fsep:
        # Canonical ordering from validate_spec is the labelled qubit order.
        a['local'] = np.stack(factors[0], axis=0)
    return dict(arrays=a, factors=factors, weights=weights, n=n, name=name, p=p,
                p_interval=iv.point(p), excitations=m, spec=spec, symmetry=symmetry,
                terms_per_partition=r, fsep=fsep, path=path,
                source_sha256=hashlib.sha256(payload).hexdigest())

def norm_upper(z, multiplicity=None):
    """Appendix B2: sum endpoint modulus bounds before the enclosed sqrt."""
    ar = np.maximum(np.abs(z[0][0]), np.abs(z[0][1]))
    ai = np.maximum(np.abs(z[1][0]), np.abs(z[1][1]))
    sq = iv.add(iv.square(iv.point(ar)), iv.square(iv.point(ai)))
    if multiplicity is not None:
        sq = iv.mul(sq, iv.point(multiplicity))
    total = iv.isum(iv.reshape(sq, (-1,)))
    result = float(iv.up(np.sqrt(total[1])))
    if not np.isfinite(result):
        raise ArithmeticError('Nonfinite residual enclosure')
    return result


def _weights(a):
    """Enclose the exact normalized stored weights in Eq. (B1)."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 1 or not len(a) or not np.all(np.isfinite(a)) or np.any(a < 0) or not np.any(a > 0):
        raise ValueError('Weights must be finite, nonnegative, and not all zero')
    s = iv.isum(iv.point(a))
    if not np.isfinite(s[1]) or s[0] <= 0:
        raise ArithmeticError('Invalid weight normalization')
    return iv.div(iv.point(a), s)


def local_elements(raw, k):
    """Rational entries (P00, P11, Re P01, Im P01) of single-qubit projectors."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim!=4 or raw.shape[1:]!=(k,2,2) or not np.all(np.isfinite(raw)):
        raise ValueError('Invalid finite local coordinates')
    a,b,c,d=[iv.point(raw[:,:,j,h]) for j,h in ((0,0),(0,1),(1,0),(1,1))]
    aa = iv.add(iv.square(a), iv.square(b))
    cc = iv.add(iv.square(c), iv.square(d))
    norm=iv.add(aa,cc)
    if np.any(norm[0]<=0) or not np.all(np.isfinite(norm[1])):
        raise ArithmeticError('Zero or uncertifiable local factor')
    diag0,diag1=iv.div(aa,norm),iv.div(cc,norm)
    off_r=iv.div(iv.add(iv.mul(a,c),iv.mul(b,d)),norm)
    off_i=iv.div(iv.sub(iv.mul(b,c),iv.mul(a,d)),norm)
    return diag0,diag1,off_r,off_i


def orbit_keys(n):
    """Allowed (a,c) and their exact integer multiplicities, Eq. (12)."""
    keys=[(a,c) for a in range(n+1) for c in range(max(0,2*a-n),a+1)]
    counts=np.array([math.comb(n,c)*math.comb(n-c,a-c)*math.comb(n-a,a-c) for a,c in keys],dtype=np.float64)
    return np.array(keys,dtype=int),counts


def orbit_reconstruction(rec):
    """Appendix A3/B2 interval recurrence: O(K N^4) work, O(K N^3) arrays.

    Unequal row/column weights are retained until the recurrence finishes.
    Every transition below encloses the arithmetic independently of JAX.
    """
    n=rec['n']; k=len(rec['weights'])
    a,d,b_real,b_imag=local_elements(rec['arrays']['local'],k)
    w=_weights(rec['weights'])
    dp=czero((k,n+1,n+1,n+1))
    dp[0][0][:,0,0,0]=1.; dp[0][1][:,0,0,0]=1.
    for q in range(n):
        def scale(v): return iv.reshape(iv.take(v,q),(k,1,1,1))
        nxt=iv.cscale(dp,scale(a))
        transitions=[((slice(None),slice(1,None),slice(None),slice(None)),
                      (slice(None),slice(None,-1),slice(None),slice(None)),
                      (scale(b_real),iv.neg(scale(b_imag)))),
                     ((slice(None),slice(None),slice(1,None),slice(None)),
                      (slice(None),slice(None),slice(None,-1),slice(None)),
                      (scale(b_real),scale(b_imag))),
                     ((slice(None),slice(1,None),slice(1,None),slice(1,None)),
                      (slice(None),slice(None,-1),slice(None,-1),slice(None,-1)),
                      (scale(d),iv.point(np.zeros((k,1,1,1)))))]
        for dest,src,factor in transitions:
            term=iv.cmul(iv.ctake(dp,src),factor)
            for comp in (0,1):
                lo,hi=iv.add(iv.take(nxt[comp],dest),term[comp])
                nxt[comp][0][dest]=lo; nxt[comp][1][dest]=hi
        dp=nxt
    keys,counts=orbit_keys(n)
    values=iv.ctake(dp,(slice(None),keys[:,0],keys[:,0],keys[:,1]))
    values=iv.cscale(values,iv.reshape(w,(k,1)))
    coeff=tuple(iv.div(iv.isum(v,axis=0),iv.point(counts)) for v in values)
    p=rec['p_interval']; D=2**n; m=rec['excitations']
    pure=iv.mul(iv.div(p,iv.point(math.comb(n,m))),iv.point((keys[:,0]==m).astype(float)))
    white=iv.mul(iv.div(iv.sub(iv.point(1.),p),iv.point(D)),iv.point((keys[:,0]==keys[:,1]).astype(float)))
    target=iv.add(pure,white),iv.point(np.zeros(len(keys)))
    residual=csub(target,coeff)
    return dict(delta=norm_upper(residual,counts),coeff=coeff,residual=residual,counts=counts,keys=keys)


def stabilizer_group(n,name):
    """Full signed Pauli group of the prescribed GHZ/open-chain Cluster target."""
    D=2**n
    if name=='GHZ':
        generators=[(D-1,0)]+[(0,(1<<(n-1))|(1<<(n-1-j))) for j in range(1,n)]
    elif name=='Cluster':
        generators=[(1<<(n-1-j),(1<<(n-j) if j>0 else 0)|(1<<(n-2-j) if j<n-1 else 0)) for j in range(n)]
    else: raise ValueError('Only GHZ and open-chain Cluster have this stabilizer definition')
    group=[(0,0,0)]
    for gx,gz in generators:
        group += [(x^gx,z^gz,(phase+2*(z&gx).bit_count())%4) for x,z,phase in group[:]]
    return [(x,z,1 if (phase-(x&z).bit_count())%4==0 else -1) for x,z,phase in group]


def stabilizer_reconstruction(rec):
    """Enclose the same Frobenius residual via orthogonal Pauli coordinates.

    The identity coefficient cancels exactly. Each other target stabilizer
    expectation is p, and Pauli orthogonality contributes the factor 1/D.
    This only evaluates the residual; the final bound remains generic Eq. (14).
    """
    n=rec['n']; k=len(rec['weights']); D=2**n
    a,d,br,bi=local_elements(rec['arrays']['local'],k)
    bloch=[None,iv.mul(iv.point(2.),br),iv.mul(iv.point(-2.),bi),iv.sub(a,d)]
    weights=_weights(rec['weights']); group=stabilizer_group(n,rec['name'])
    lo=[]; hi=[]
    for x,z,sign in group[1:]:
        product=iv.point(np.full(k,float(sign)))
        for j in range(n):
            bit=1<<(n-1-j); xb=bool(x&bit); zb=bool(z&bit)
            code=2 if xb and zb else 1 if xb else 3 if zb else 0
            if code: product=iv.mul(product,iv.take(bloch[code],j))
        v=iv.isum(iv.mul(weights,product))
        e=iv.sub(rec['p_interval'],v)
        lo.append(e[0]);hi.append(e[1])
    residual=(np.array(lo),np.array(hi))
    upper=np.maximum(np.abs(residual[0]),np.abs(residual[1]))
    sumsq=iv.isum(iv.square(iv.point(upper)))
    delta=float(iv.up(np.sqrt(iv.div(sumsq,iv.point(D))[1])))
    if not np.isfinite(delta):
        raise ArithmeticError('Nonfinite stabilizer enclosure')
    return dict(delta=delta, residual_pauli=residual)


def target_density(n,name,p,excitations=None):
    """Enclose Eq. (2) from the rational projector entries in Eq. (15)."""
    D=2**n
    signs=np.zeros(D,int)
    if name=='GHZ': signs[[0,D-1]]=1
    elif name=='Cluster':
        for i in range(D):
            bits=[(i>>(n-1-j))&1 for j in range(n)]
            signs[i]=(-1)**sum(bits[j]*bits[j+1] for j in range(n-1))
    elif name in ('W','Dicke'):
        m=1 if name=='W' else (n//2 if excitations is None else excitations)
        for i in range(D): signs[i]=int(i.bit_count()==m)
    else: raise ValueError(name)
    projector=iv.div(iv.point(signs[:,None]*signs[None,:]),iv.point(np.count_nonzero(signs)))
    white=iv.mul(iv.div(iv.sub(iv.point(1),iv.point(p)),iv.point(D)),iv.point(np.eye(D)))
    return iv.add(iv.mul(iv.point(p),projector),white),iv.point(np.zeros((D,D)))


def block_projector(raw):
    """Enclose z z^dagger / (z^dagger z), directly from stored coordinates (B1)."""
    real, imag = iv.point(raw[:, 0]), iv.point(raw[:, 1])
    norm = iv.isum(iv.add(iv.square(real), iv.square(imag)))
    iv.finite(norm)
    if norm[0] <= 0:
        raise ArithmeticError('Nonpositive normalization lower endpoint')
    rc, ic = iv.reshape(real, (-1, 1)), iv.reshape(imag, (-1, 1))
    rr, ir = iv.reshape(real, (1, -1)), iv.reshape(imag, (1, -1))
    return (iv.div(iv.add(iv.mul(rc, rr), iv.mul(ic, ir)), norm),
            iv.div(iv.sub(iv.mul(ic, rr), iv.mul(rc, ir)), norm))


def interval_ensemble(rec):
    """Stream the exact-state enclosure (B1); dense fallback for all partitions."""
    n, D = rec['n'], 2**rec['n']
    r = rec['terms_per_partition']
    weights = _weights(rec['weights'])
    sigma = iv.czero((D, D))
    for pi, partition in enumerate(rec['spec']['partitions']):
        order = [q for block in partition for q in block]
        permutation = [order.index(q) for q in range(n)]
        axes = permutation + [n+q for q in permutation]
        for term in range(r):
            product = iv.point(np.ones((1, 1))), iv.point(np.zeros((1, 1)))
            length = 1
            for raw in rec['factors'][pi]:
                local = block_projector(raw[term])
                size = raw.shape[1]
                product = iv.creshape(iv.cmul(iv.creshape(product, (length, 1, length, 1)),
                                              iv.creshape(local, (1, size, 1, size))),
                                      (length*size, length*size))
                length *= size
            product = tuple(tuple(x.reshape((2,)*(2*n)).transpose(axes).reshape(D, D)
                                  for x in component) for component in product)
            sigma = iv.cadd(sigma, iv.cscale(product, iv.take(weights, pi*r+term)))
    return symmetry_average(sigma, rec)


def symmetry_average(sigma, rec):
    """Eq. (5): interval stabilizer twirl, or Eqs. (9),(12) orbit averaging."""
    symmetry, n = rec['symmetry'], rec['n']
    D = 2**n
    if symmetry == 'none':
        return sigma
    if symmetry == 'stabilizer':
        if rec['name'] == 'GHZ':
            generators = [(D-1, 0)] + [(0, (1<<(n-1)) | (1<<(n-1-j))) for j in range(1,n)]
        else:
            generators = [(1<<(n-1-j), (1<<(n-j) if j > 0 else 0) |
                           (1<<(n-2-j) if j < n-1 else 0)) for j in range(n)]
        indices = np.arange(D)
        for xmask, zmask in generators:
            index = indices ^ xmask
            signs = np.array([(-1)**int(i & zmask).bit_count() for i in index])
            changed = iv.cscale(iv.ctake(sigma, np.ix_(index, index)),
                                iv.point(signs[:,None]*signs[None,:]))
            sigma = iv.cscale(iv.cadd(sigma, changed), iv.point(.5))
        return sigma
    groups = {}
    for row in range(D):
        for col in range(D):
            if row.bit_count() == col.bit_count():
                groups.setdefault((row.bit_count(), (row & col).bit_count()), []).append((row,col))
    result = iv.czero((D,D))
    for positions in groups.values():
        rows, cols = np.asarray(positions).T
        for component in (0,1):
            mean = iv.div(iv.isum(iv.take(sigma[component], (rows,cols))), iv.point(len(positions)))
            result[component][0][rows,cols], result[component][1][rows,cols] = mean
    return result


def dense_reconstruction(rec):
    sigma = interval_ensemble(rec)
    target = target_density(rec['n'], rec['name'], rec['p'], rec['excitations'])
    for component in sigma + target:
        iv.finite(component)
    residual = iv.csub(target, sigma)
    return dict(delta=norm_upper(residual))


def certify(path, method='auto'):
    """Certify the saved state using Eq. (14), or raise on invalid enclosures.

    ``auto`` uses compressed coordinates only for fully separable seeds and a
    validated full twirl. General block ensembles use dense reconstruction.
    A large finite residual still gives a valid, more conservative certificate.
    No optimizer success threshold is applied here.
    """
    started = time.perf_counter()
    with np.errstate(over='ignore', invalid='ignore', under='ignore', divide='ignore'):
        rec = load_record(path)
        compressed = rec['fsep'] and rec['symmetry'] != 'none'
        if method == 'auto':
            method = 'compressed' if compressed else 'dense'
        if method not in ('dense', 'compressed'):
            raise ValueError('method must be auto, dense, or compressed')
        if method == 'compressed' and not compressed:
            raise ValueError('Compressed verification requires fully separable seeds and a full twirl')
        if method == 'dense':
            info = dense_reconstruction(rec)
        elif rec['symmetry'] == 'orbit':
            info = orbit_reconstruction(rec)
        else:
            info = stabilizer_reconstruction(rec)
        delta = float(info['delta'])
        if not np.isfinite(delta) or delta < 0:
            raise ArithmeticError('Invalid residual enclosure')
        D = 2**rec['n']
        # Python integer arithmetic is exact. This integer is exactly
        # representable in binary64 for the validated range n <= 10.
        C_upper = float(iv.sqrt(iv.point(D*(D*D-1)))[1])
        B_upper = float(iv.mul(iv.point(C_upper), iv.point(delta))[1])
        denominator = float(iv.add(iv.point(1.), iv.point(B_upper))[1])
        lower = max(0., float(iv.down(rec['p']/denominator)))
        if not all(np.isfinite(x) for x in (C_upper, B_upper, denominator, lower)):
            raise ArithmeticError('Nonfinite certificate endpoint')
        if B_upper < 0 or not 0 <= lower <= rec['p']:
            raise ArithmeticError('Invalid correction or visibility interval')
    source_files = ('certification.py', 'intervals.py', 'structures.py')
    source_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                     for name in source_files}
    return dict(status='certified', n=rec['n'], state=rec['name'], excitations=rec['excitations'],
                structure=rec['spec'], symmetry=rec['symmetry'], p_test=rec['p'],
                k_total=len(rec['weights']), terms_per_partition=rec['terms_per_partition'],
                verifier_method=method, residual_frobenius_upper=delta,
                constant_upper=C_upper, correction_upper=B_upper,
                selected_bound='paper_eq14_generic', certified_lower=lower,
                certified_lower_decimal=str(Decimal.from_float(lower).quantize(
                    Decimal('0.000000000000000001'), rounding=ROUND_FLOOR)),
                source_file=str(rec['path'].resolve()), source_sha256=rec['source_sha256'],
                verifier_sha256=source_hashes, elapsed_seconds=time.perf_counter()-started,
                guarantee='rho(p_L) belongs to the declared convex partition class; no global optimality claim',
                arithmetic_assumptions='IEEE-754 binary64 correctly rounded basic arithmetic and sqrt; gradual underflow; nextafter outward at every arithmetic operation',
                formula='Eq. (14): B_up=up[sqrt(D(D^2-1))*delta_up], p_L=down[p_test/up(1+B_up)]')
