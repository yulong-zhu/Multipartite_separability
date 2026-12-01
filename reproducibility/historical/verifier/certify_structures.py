"""Independent interval verifier for grouped decompositions (NumPy only).

For a convex structure class C containing all fully separable states, the
original Pauli separable-ball correction remains in C. It certifies membership
in C, not full separability of a grouped ensemble.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
import certify as iv
from structure_spec import validate_spec, bipartitions, canonical_partition


def _projector(raw):
    if raw.ndim != 2 or raw.shape[1] != 2 or not np.all(np.isfinite(raw)):
        raise ValueError('Invalid block coordinates')
    a, b = iv.point(raw[:, 0]), iv.point(raw[:, 1])
    norm = iv.isum(iv.add(iv.square(a), iv.square(b)))
    if norm[0] <= 0:
        raise ArithmeticError('Zero or uncertifiable block norm')
    aa, bb = iv.reshape(a, (-1, 1)), iv.reshape(b, (-1, 1))
    at, bt = iv.reshape(a, (1, -1)), iv.reshape(b, (1, -1))
    real = iv.div(iv.add(iv.mul(aa, at), iv.mul(bb, bt)), norm)
    imag = iv.div(iv.sub(iv.mul(bb, at), iv.mul(aa, bt)), norm)
    return real, imag


def interval_grouped(f, spec):
    n, D = spec['n'], 2**spec['n']
    r = int(f['terms_per_partition'])
    if r < 1:
        raise ValueError('Invalid term count')
    parts = spec['partitions']
    weights = np.asarray(f['weights_rational'], dtype=np.float64)
    if weights.shape != (len(parts)*r,) or not np.all(np.isfinite(weights)) or np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError('Invalid weights')
    w = iv.div(iv.point(weights), iv.isum(iv.point(weights)))
    sigma = iv.point(np.zeros((D, D))), iv.point(np.zeros((D, D)))
    for pi, partition in enumerate(parts):
        raw = [np.asarray(f[f'factor_{pi}_{j}']) for j in range(len(partition))]
        for a, g in zip(raw, partition):
            if a.shape != (r, 2**len(g), 2) or not np.all(np.isfinite(a)):
                raise ValueError('Block shape or finite-value check failed')
        order = [q for block in partition for q in block]
        perm = [order.index(q) for q in range(n)]
        axes = perm + [n+q for q in perm]
        for term in range(r):
            product = iv.point(np.ones((1, 1))), iv.point(np.zeros((1, 1)))
            length = 1
            for a in raw:
                local = _projector(a[term])
                dim = a.shape[1]
                product = iv.creshape(iv.cmul(iv.creshape(product, (length, 1, length, 1)),
                                              iv.creshape(local, (1, dim, 1, dim))),
                                      (length*dim, length*dim))
                length *= dim
            product = tuple(tuple(np.transpose(x.reshape((2,)*(2*n)), axes).reshape(D, D)
                                  for x in component) for component in product)
            sigma = iv.cadd(sigma, iv.cscale(product, iv.take(w, pi*r+term)))
    return sigma


def certify_grouped(path, out=None):
    started = time.perf_counter()
    path = Path(path)
    with np.load(path, allow_pickle=False) as f:
        if str(f['format_version']) != 'grouped_v1':
            raise ValueError('Unknown checkpoint format')
        n, name, p = int(f['n']), str(f['name']), float(f['p'])
        if not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError('Invalid p')
        spec = validate_spec(json.loads(str(f['spec_json'])))
        if n != spec['n']:
            raise ValueError('n mismatch')
        sigma = interval_grouped(f, spec)
        target = iv.target_density(n, name, p)
        real, imag = iv.sub(target[0], sigma[0]), iv.sub(target[1], sigma[1])
        ar = np.maximum(np.abs(real[0]), np.abs(real[1]))
        ai = np.maximum(np.abs(imag[0]), np.abs(imag[1]))
        sq = iv.add(iv.square(iv.point(ar)), iv.square(iv.point(ai)))
        delta = float(iv.up(np.sqrt(iv.isum(iv.reshape(sq, (-1,)))[1])))
        D = 2**n
        b = float(iv.up(iv.up(math.sqrt(D*(D*D-1)))*delta))
        if not np.isfinite(b):
            raise ArithmeticError('Nonfinite residual enclosure')
        lower = max(0., float(iv.down(p/iv.up(1+b))))
        count = int(len(f['weights_rational']))
    result = dict(n=n, state=name, structure=spec, p_test=p,
                  certified_lower=lower, residual_frobenius_upper=delta,
                  pauli_l1_upper=b, k_total=count,
                  guarantee='rho(p_L) belongs to the declared convex partition class',
                  certificate_type='sufficient membership bound; not optimality or entanglement proof',
                  correction='convex combination of saved grouped ensemble and a fully separable Pauli-ball state',
                  formula='p_L = round_down[p_test / round_up(1 + B_upper)]',
                  arithmetic_assumption='IEEE-754 binary64 basic operations; outward nextafter; no BLAS in interval reconstruction',
                  source_file=path.name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  elapsed_seconds=time.perf_counter()-started)
    if out is not None:
        Path(out).write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    return result


def certify_checkpoint(path, out=None):
    with np.load(path, allow_pickle=False) as f:
        grouped = 'format_version' in f
    if grouped:
        return certify_grouped(path, out)
    return iv.certify_file(path, out, verbose=False)


def verify_fbsep(manifest_path):
    """Recompute every cut certificate; never trust saved scalar lower bounds."""
    manifest_path = Path(manifest_path)
    m = json.loads(manifest_path.read_text(encoding='utf-8'))
    if m.get('structure') != 'FBSEP':
        raise ValueError('Expected an FBSEP manifest')
    n, name = int(m['n']), m['state']
    expected = {canonical_partition(p, n) for p in bipartitions(n)}
    observed, certificates = set(), []
    for item in m['cuts']:
        cut = canonical_partition(item['partition'], n)
        if cut in observed:
            raise ValueError('Duplicate cut')
        observed.add(cut)
        if item['checkpoint'] is None:
            # Only the trivial maximally mixed point is certified for this cut.
            certificates.append(dict(certified_lower=0., proof='maximally mixed state'))
            continue
        c = certify_grouped(manifest_path.parent/item['checkpoint'])
        if c['n'] != n or c['state'] != name or c['structure']['kind'] != 'FIXED':
            raise ValueError('FBSEP child mismatch')
        if canonical_partition(c['structure']['partitions'][0], n) != cut:
            raise ValueError('Wrong cut in checkpoint')
        certificates.append(c)
    if observed != expected:
        raise ValueError('Missing or extra bipartitions')
    return dict(n=n, state=name, structure='FBSEP',
                certified_lower=min(c['certified_lower'] for c in certificates),
                cut_certificates=certificates,
                guarantee='intersection of all bipartition separability classes; extend each certificate downwards by mixing with I/D')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path')
    a = parser.parse_args()
    result = verify_fbsep(a.path) if Path(a.path).suffix == '.json' else certify_checkpoint(a.path)
    print(json.dumps(result, indent=2, ensure_ascii=False))
