"""Independent, NumPy-only certificates ON the declared physical noise path.

Buffer proof: E=rho-(1-mu)*sigma-mu*I/D. If ||E||_F <= mu/c,
c=sqrt(D*(D^2-1)), then rho belongs to the candidate's convex structure class.
The noise parameter is unchanged. The Pauli expansion proves the ball radius.
Global white noise additionally admits the original residual-shrink bound.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
import certify as iv
from certify_structures import interval_grouped
from structure_spec import validate_spec, bipartitions, canonical_partition
from noise_models import validate_target, interval_density, density, monotone_path


def norm_upper(z):
    ar = np.maximum(np.abs(z[0][0]), np.abs(z[0][1]))
    ai = np.maximum(np.abs(z[1][0]), np.abs(z[1][1]))
    squared = iv.add(iv.square(iv.point(ar)), iv.square(iv.point(ai)))
    result = float(iv.up(np.sqrt(iv.isum(iv.reshape(squared, (-1,)))[1])))
    if not np.isfinite(result):
        raise ArithmeticError('Nonfinite residual enclosure')
    return result


def csub(a, b):
    return iv.sub(a[0], b[0]), iv.sub(a[1], b[1])


def pauli_factor(n):
    d = 2**n
    return float(iv.up(math.sqrt(d*(d*d-1))))


def endpoint_certificate(target, spec):
    target = validate_target(target); spec = validate_spec(spec)
    if target['n'] != spec['n']:
        raise ValueError('n mismatch')
    if target['strength'] != 1.:
        raise ValueError('Analytic endpoint certificate requires strength=1')
    return dict(status='certified', certified_strength=1., target=target, structure=spec,
                proof='At q=1: I/D, computational-basis diagonal state, or |0...0><0...0|; extra white mixing preserves FSEP.',
                certificate_type='analytic fully separable endpoint')


def certify_noise_checkpoint(path):
    started = time.perf_counter(); path = Path(path)
    with np.load(path, allow_pickle=False) as f:
        if str(f['format_version']) != 'noise_v1':
            raise ValueError('Not a noise_v1 checkpoint')
        target = validate_target(json.loads(str(f['target_json'])))
        spec = validate_spec(json.loads(str(f['spec_json'])))
        if target['n'] != spec['n']:
            raise ValueError('n mismatch')
        n, d = target['n'], 2**target['n']
        mu = float(f['buffer'])
        if not np.isfinite(mu) or not 0 <= mu < 1:
            raise ValueError('Invalid buffer')
        weights = np.asarray(f['weights_rational'])
        if weights.ndim != 1 or not np.all(np.isfinite(weights)) or np.any(weights < 0) or not np.any(weights > 0):
            raise ValueError('Invalid weights')
        kind = str(f['candidate_kind'])
        if kind == 'grouped':
            if bool(f['symmetry']):
                raise ValueError('Grouped checkpoints must not apply an unverified twirl')
            sigma = interval_grouped(f, spec)
        elif kind == 'product':
            if spec['kind'] != 'FSEP':
                raise ValueError('Product checkpoint must declare FSEP')
            raw = np.asarray(f['local'])
            if raw.shape != (n, len(weights), 2, 2) or not np.all(np.isfinite(raw)):
                raise ValueError('Invalid local factors')
            name = str(f['twirl_name'])
            if name not in ('GHZ', 'W', 'Dicke', 'Cluster'):
                raise ValueError('Unknown twirl')
            sigma = iv.interval_ensemble(raw, weights, n, name, bool(f['symmetry']))
        else:
            raise ValueError('Unknown candidate kind')
        rho = interval_density(target)
        mixed = iv.point(np.eye(d)/d), iv.point(np.zeros((d,d)))
        reconstructed = iv.cadd(iv.cscale(sigma, iv.sub(iv.point(1.),iv.point(mu))),
                                iv.cscale(mixed, iv.point(mu)))
        delta_buffer = norm_upper(csub(rho, reconstructed))
        delta_original = norm_upper(csub(rho, sigma))
        c = pauli_factor(n)
        buffer_cost = float(iv.up(c*delta_buffer))
        margin_lower = float(iv.down(mu-buffer_cost))
        exact = mu > 0 and buffer_cost <= mu
        q_cert = target['strength'] if exact else None
        method = 'same-point buffer and Pauli-ball proof' if exact else None
        if target['noise'] == 'global_white':
            b = iv.point(float(iv.up(c*delta_original)))
            # q' = 1-(1-q)/(1+b). Fixed extra white mixing cancels in this equation.
            q_shift = min(1., max(0., float(iv.sub(iv.point(1.),
                iv.div(iv.sub(iv.point(1.),iv.point(target['strength'])),
                       iv.add(iv.point(1.),b)))[1])))
            if q_cert is None or q_shift < q_cert:
                q_cert, method = q_shift, 'global-white residual shrink to a noisier path point'
        if target['strength'] == 1.:
            q_cert, method = 1., 'analytic fully separable endpoint'
    return dict(status='certified' if q_cert is not None else 'unresolved',
                target=target, structure=spec, trial_strength=target['strength'],
                certified_strength=q_cert, certifies_trial_point=exact or target['strength']==1.,
                certificate_type=method, buffer=mu,
                buffer_residual_upper=delta_buffer, original_residual_upper=delta_original,
                buffer_margin_lower=margin_lower, pauli_factor_upper=c,
                source_file=path.name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                elapsed_seconds=time.perf_counter()-started,
                arithmetic_assumption='IEEE-754 binary64 basic operations and sqrt; outward nextafter; no BLAS in interval residual reconstruction',
                guarantee='Membership in the declared structure at certified_strength only; no global optimality claim')


def partial_transpose(matrix, n, cut):
    axes = list(range(2*n))
    for q in cut:
        axes[q], axes[n+q] = axes[n+q], axes[q]
    return np.transpose(matrix.reshape((2,)*(2*n)), axes).reshape(2**n,2**n)


def _quadratic_interval(matrix, vector):
    v = iv.point(vector.real), iv.point(vector.imag)
    conjugate = v[0], iv.neg(v[1])
    factors = iv.cmul(iv.creshape(conjugate,(-1,1)), iv.creshape(v,(1,-1)))
    real = iv.cmul(matrix, factors)[0]
    return iv.isum(iv.reshape(real,(-1,)))


@lru_cache(maxsize=12)
def _gme_overlap_upper(n, state, excitations):
    """Bound max_biseparable |<psi|phi>|^2, with no floating SVD assumption.

    For every cut, lambda_max(Tr_B |psi><psi|) <= max absolute row sum.
    All cuts are checked with outward interval arithmetic. The bound can be
    loose but cannot turn a biseparable state into a false GME certificate.
    """
    projector=iv.target_density(n,state,1.,excitations)
    upper=0.
    for a,b in bipartitions(n):
        if len(a)>len(b):a,b=b,a
        order=tuple(a)+tuple(b); da,db=2**len(a),2**len(b)
        axes=order+tuple(n+i for i in order)
        reduced=[]
        for component in projector:
            diagonal=tuple(np.diagonal(np.transpose(x.reshape((2,)*(2*n)),axes)
                .reshape(da,db,da,db),axis1=1,axis2=3) for x in component)
            reduced.append(iv.isum(diagonal,axis=2))
        ar=np.maximum(np.abs(reduced[0][0]),np.abs(reduced[0][1]))
        ai=np.maximum(np.abs(reduced[1][0]),np.abs(reduced[1][1]))
        squared=iv.add(iv.square(iv.point(ar)),iv.square(iv.point(ai)))
        modulus=iv.up(np.sqrt(squared[1]))
        rows=iv.isum(iv.point(modulus),axis=1)[1]
        upper=max(upper,float(np.max(rows)))
    return min(1.,upper)


def _fidelity_lower(target, state):
    p=iv.target_density(target['n'],state,1.,target['excitations'])
    rho=interval_density(target)
    transposed=tuple(tuple(x.T for x in c) for c in rho)
    products=iv.cmul(p,transposed)[0]
    return float(iv.isum(iv.reshape(products,(-1,)))[0])


def _gme_exclusion(target,spec):
    if spec['kind']!='FBSEP' and any(len(p)<2 for p in validate_spec(spec)['partitions']):
        return dict(status='unresolved',reason='The structure includes the one-block class of all states')
    states=('GHZ','W') if target['state']=='GHZ_W' else (target['state'],)
    for state in states:
        alpha=_gme_overlap_upper(target['n'],state,target['excitations'])
        fidelity=_fidelity_lower(target,state)
        if fidelity>alpha:
            return dict(status='certified_outside',target=target,structure_kind=spec['kind'],
                witness_type='fidelity_gme',projector_state=state,
                biseparable_overlap_upper=alpha,fidelity_lower=fidelity,
                interpretation='Genuine multipartite entanglement: fidelity exceeds a rigorous overlap bound over ALL bipartitions')
    return dict(status='unresolved',reason='The sufficient GME witness did not detect this point')


def negative_membership(target, spec, all_cuts=False):
    """Verified NPT witness where it logically excludes the requested class.

    NPT does NOT exclude BSEP, KPART in general, or k-producibility. For those
    classes a separate, sufficient fidelity GME witness is tried instead.
    Eigensolvers only propose an NPT vector; its sign is interval-checked.
    """
    target = validate_target(target)
    n = target['n']
    kind = spec['kind']
    if kind in ('FSEP', 'FBSEP'):
        cuts = [p[0] for p in bipartitions(n)]
    elif kind == 'FIXED':
        blocks = validate_spec(spec)['partitions'][0]
        cuts = [tuple(q for i,b in enumerate(blocks) if mask & (1<<i) for q in b)
                for mask in range(1, 2**(len(blocks)-1))]
    else:
        return _gme_exclusion(target,spec)
    rho = density(target)
    interval_rho = None
    numerical_min = 0.; found = []
    for cut in cuts:
        vals, vecs = np.linalg.eigh(partial_transpose(rho,n,cut))
        numerical_min = min(numerical_min, float(vals[0]))
        if vals[0] < -1e-12:
            if interval_rho is None:
                interval_rho = interval_density(target)
            m = tuple(tuple(partial_transpose(a,n,cut) for a in component) for component in interval_rho)
            v = vecs[:,0]
            lo, hi = _quadratic_interval(m,v)
            if hi < 0:
                found.append(dict(cut=list(cut), expectation_upper=float(hi),
                                  vector_real=v.real.tolist(), vector_imag=v.imag.tolist()))
                if not all_cuts:
                    break
    return dict(status='certified_outside' if found else 'unresolved', target=target,
                structure_kind=kind, witness_type='npt',numerical_min_pt_eigenvalue=numerical_min,
                witnesses=found,
                interpretation='NPT excludes the named class only; it is not a GME certificate for BSEP')


def verify_exclusion(record, spec):
    """Recheck saved vectors without trusting stored eigenvalues or signs."""
    target = validate_target(record['target']); n = target['n']
    if n != spec['n']:
        raise ValueError('n mismatch')
    if record.get('witness_type')=='fidelity_gme':
        if spec['kind']!='FBSEP' and any(len(p)<2 for p in validate_spec(spec)['partitions']):
            raise ValueError('GME does not exclude the class of all states')
        state=record['projector_state']
        if state not in ('GHZ','W','Dicke','Cluster'):
            raise ValueError('Unknown witness projector')
        alpha=_gme_overlap_upper(n,state,target['excitations'])
        return _fidelity_lower(target,state)>alpha
    if spec['kind'] in ('FSEP', 'FBSEP'):
        allowed = {tuple(p[0]) for p in bipartitions(n)}
    elif spec['kind'] == 'FIXED':
        b = validate_spec(spec)['partitions'][0]
        allowed = {tuple(q for i,g in enumerate(b) if mask & (1<<i) for q in g)
                   for mask in range(1,2**(len(b)-1))}
    else:
        raise ValueError('NPT does not exclude this structure class')
    rho = interval_density(target); checks = []
    for w in record.get('witnesses',[]):
        if tuple(w['cut']) not in allowed:
            raise ValueError('Witness cut not valid for the declared class')
        v = np.array(w['vector_real'])+1j*np.array(w['vector_imag'])
        if v.shape != (2**n,) or not np.all(np.isfinite(v)):
            raise ValueError('Invalid witness vector')
        m = tuple(tuple(partial_transpose(a,n,w['cut']) for a in c) for c in rho)
        checks.append(float(_quadratic_interval(m,v)[1]))
    return bool(checks) and min(checks)<0


def _same_path(a,b):
    return {k:v for k,v in a.items() if k!='strength'} == {k:v for k,v in b.items() if k!='strength'}


def _check_reported_bounds(result,lower,upper):
    lo,hi=float(result['noise_threshold_lower']),float(result['noise_threshold_upper'])
    if not np.isfinite(lo+hi) or not 0<=lo<=hi<=1 or lo>lower or hi<upper:
        raise ArithmeticError('Saved bounds are not supported by recomputed certificates')


def verify_result(path):
    """Recompute bounds from saved checkpoints/witnesses, including FBSEP coverage."""
    path = Path(path); result = json.loads(path.read_text(encoding='utf-8'))
    if result.get('format')=='noise_point_v1':
        target=validate_target(result['target']);spec=validate_spec(result['structure'])
        if target['n']!=spec['n']:
            raise ValueError('Point structure/target n mismatch')
        best=None;same=False;count=0
        for item in result.get('history',[]):
            if not item.get('checkpoint'):continue
            c=certify_noise_checkpoint(path.parent/item['checkpoint'])
            if c['target']!=target or c['structure']!=spec:
                raise ValueError('Point checkpoint mismatch')
            count+=1;same=same or c['certifies_trial_point']
            q=c['certified_strength']
            if q is not None:best=q if best is None else min(best,q)
        if target['strength']==1.:
            endpoint_certificate(target,spec);best=1.;same=True
        record=result.get('exclusion',{})
        outside=False
        if record.get('status')=='certified_outside':
            if record['target']!=target:raise ValueError('Point witness target mismatch')
            outside=verify_exclusion(record,spec)
        if same and outside:raise ArithmeticError('Contradictory point certificates')
        if result.get('trial_point_certified',False) and not same:
            raise ArithmeticError('Saved trial-point claim is not supported')
        return dict(status='verified',trial_point_certified=same,certified_strength=best,
                    certified_outside=outside,checkpoints_checked=count)
    target = validate_target(result['target_path'])
    if result['structure']['n'] != target['n']:
        raise ValueError('Result structure/target n mismatch')
    if not monotone_path(target):
        raise ValueError('A boundary result must use a monotone path')
    if result.get('structure',{}).get('kind') == 'FBSEP':
        expected = {canonical_partition(p,target['n']) for p in bipartitions(target['n'])}
        seen = set(); children = []
        for item in result['cuts']:
            cut = canonical_partition(item['partition'],target['n'])
            if cut in seen:
                raise ValueError('Duplicate cut')
            seen.add(cut)
            child_path = path.parent/item['result_file']
            child_raw = json.loads(child_path.read_text(encoding='utf-8'))
            if not _same_path(child_raw['target_path'],target):
                raise ValueError('Child noise path mismatch')
            cs = validate_spec(child_raw['structure'])
            if cs['kind']!='FIXED' or canonical_partition(cs['partitions'][0],target['n'])!=cut:
                raise ValueError('Wrong cut in child')
            children.append(verify_result(child_path))
        if seen != expected:
            raise ValueError('Missing or extra bipartitions')
        lower=max(c['noise_threshold_lower'] for c in children)
        upper=max(c['noise_threshold_upper'] for c in children)
        _check_reported_bounds(result,lower,upper)
        return dict(structure='FBSEP', noise_threshold_lower=lower,
                    noise_threshold_upper=upper,certified_strength=upper,
                    cuts_checked=len(children), status='verified',reported_bounds_supported=True)
    spec = validate_spec(result['structure'])
    upper = 1.; lower = 0.; checked = 0
    endpoint_certificate(dict(target,strength=1.),spec)
    for item in result.get('history',[]):
        if item.get('checkpoint'):
            cert = certify_noise_checkpoint(path.parent/item['checkpoint'])
            if cert['structure'] != spec or not _same_path(cert['target'],target):
                raise ValueError('Checkpoint path or structure mismatch')
            if cert['certified_strength'] is not None:
                upper = min(upper,cert['certified_strength'])
            checked += 1
        if item.get('exclusion',{}).get('status')=='certified_outside':
            rec = item['exclusion']
            if not _same_path(rec['target'],target):
                raise ValueError('Witness path mismatch')
            if verify_exclusion(rec,spec):
                lower=max(lower,rec['target']['strength'])
    if lower>upper:
        raise ArithmeticError('Contradictory certificates')
    _check_reported_bounds(result,lower,upper)
    return dict(status='verified', structure=spec['kind'], noise_threshold_lower=lower,
                noise_threshold_upper=upper, certified_strength=upper, checkpoints_checked=checked,
                reported_bounds_supported=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path')
    a = p.parse_args()
    answer = verify_result(a.path) if Path(a.path).suffix=='.json' else certify_noise_checkpoint(a.path)
    print(json.dumps(answer, indent=2, ensure_ascii=False, allow_nan=False))
